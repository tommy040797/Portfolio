"""Admin-Bereich: Passwort-Login (Setup beim ersten Aufruf) und Lebenslauf-Upload.

Alles im persistenten Datenverzeichnis (DATA_DIR, im Container /app/data):
  - admin_password.json  -> PBKDF2-Hash des Admin-Passworts (Datei loeschen = Passwort-Reset)
  - session_secret       -> Schluessel zum Signieren der Session-Cookies (wird automatisch erzeugt)
  - Lebenslauf.pdf       -> hochgeladener Lebenslauf (sonst Fallback aus frontend/resource)
"""
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time
from datetime import datetime, timezone

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(PROJECT_DIR, "data"))
os.makedirs(DATA_DIR, exist_ok=True)

PASSWORD_FILE = os.path.join(DATA_DIR, "admin_password.json")
SECRET_FILE = os.path.join(DATA_DIR, "session_secret")
CV_FILE = os.path.join(DATA_DIR, "Lebenslauf.pdf")
CV_FALLBACK = os.path.join(PROJECT_DIR, "frontend", "resource", "Lebenslauf.pdf")

COOKIE_NAME = "admin_session"
SESSION_SECONDS = 8 * 60 * 60
PBKDF2_ITERATIONS = 300_000
MIN_PASSWORD_LENGTH = 8
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 15 * 60
MAX_PDF_BYTES = 10 * 1024 * 1024

router = APIRouter()
_file_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Passwort-Hash
# ---------------------------------------------------------------------------
def _hash_password(password: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)


def _load_password_record():
    try:
        with open(PASSWORD_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _setup_required() -> bool:
    return _load_password_record() is None


def _verify_password(password: str) -> bool:
    record = _load_password_record()
    if not record:
        return False
    expected = bytes.fromhex(record["hash"])
    actual = _hash_password(password, bytes.fromhex(record["salt"]), int(record["iterations"]))
    return hmac.compare_digest(expected, actual)


def _create_password(password: str) -> bool:
    """Legt die Passwort-Datei exklusiv an. False, falls sie schon existiert."""
    salt = secrets.token_bytes(16)
    record = {
        "algo": "pbkdf2_sha256",
        "iterations": PBKDF2_ITERATIONS,
        "salt": salt.hex(),
        "hash": _hash_password(password, salt, PBKDF2_ITERATIONS).hex(),
    }
    try:
        fd = os.open(PASSWORD_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(record, f)
    return True


# ---------------------------------------------------------------------------
# Session-Cookie (signiert, an aktuellen Passwort-Hash gebunden)
# ---------------------------------------------------------------------------
def _session_secret() -> bytes:
    with _file_lock:
        try:
            with open(SECRET_FILE, "rb") as f:
                secret = f.read()
            if len(secret) >= 32:
                return secret
        except FileNotFoundError:
            pass
        secret = secrets.token_bytes(32)
        fd = os.open(SECRET_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(secret)
        return secret


def _signing_key() -> bytes:
    # Passwort-Hash einbeziehen: Reset (Datei loeschen) macht alte Sessions ungueltig.
    record = _load_password_record() or {}
    return _session_secret() + record.get("hash", "").encode()


def _sign(payload: str) -> str:
    return hmac.new(_signing_key(), payload.encode(), hashlib.sha256).hexdigest()


def _create_session_token() -> str:
    payload = f"{int(time.time()) + SESSION_SECONDS}.{secrets.token_hex(8)}"
    return f"{payload}.{_sign(payload)}"


def _is_authenticated(request: Request) -> bool:
    token = request.cookies.get(COOKIE_NAME)
    if not token or _setup_required():
        return False
    try:
        expires, nonce, signature = token.split(".")
        if int(expires) < time.time():
            return False
    except ValueError:
        return False
    return hmac.compare_digest(signature, _sign(f"{expires}.{nonce}"))


def _set_session_cookie(request: Request, response: Response):
    response.set_cookie(
        COOKIE_NAME,
        _create_session_token(),
        max_age=SESSION_SECONDS,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
        path="/",
    )


def _require_auth(request: Request):
    if not _is_authenticated(request):
        raise HTTPException(status_code=401, detail="Nicht angemeldet")


# ---------------------------------------------------------------------------
# Rate-Limit fuer Login (pro IP)
# ---------------------------------------------------------------------------
_attempts = {}  # ip -> {"fails": int, "locked_until": float}
_attempts_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _check_lockout(ip: str):
    with _attempts_lock:
        entry = _attempts.get(ip)
        if entry and entry["locked_until"] > time.time():
            minutes = int((entry["locked_until"] - time.time()) // 60) + 1
            raise HTTPException(
                status_code=429,
                detail=f"Zu viele Fehlversuche. Bitte in {minutes} Minute(n) erneut versuchen.",
            )


def _register_failure(ip: str):
    with _attempts_lock:
        entry = _attempts.setdefault(ip, {"fails": 0, "locked_until": 0.0})
        if entry["locked_until"] and entry["locked_until"] <= time.time():
            entry["fails"] = 0
            entry["locked_until"] = 0.0
        entry["fails"] += 1
        if entry["fails"] >= MAX_FAILED_ATTEMPTS:
            entry["locked_until"] = time.time() + LOCKOUT_SECONDS


def _reset_failures(ip: str):
    with _attempts_lock:
        _attempts.pop(ip, None)


# ---------------------------------------------------------------------------
# Lebenslauf
# ---------------------------------------------------------------------------
def current_cv_path():
    if os.path.exists(CV_FILE):
        return CV_FILE
    if os.path.exists(CV_FALLBACK):
        return CV_FALLBACK
    return None


def _cv_info():
    path = current_cv_path()
    if not path:
        return {"exists": False}
    stat = os.stat(path)
    return {
        "exists": True,
        "custom": path == CV_FILE,
        "size": stat.st_size,
        "updated_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Routen
# ---------------------------------------------------------------------------
class PasswordBody(BaseModel):
    password: str


@router.get("/cv/pdf")
def get_cv_pdf():
    path = current_cv_path()
    if not path:
        raise HTTPException(status_code=404, detail="Lebenslauf nicht gefunden")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename="Lebenslauf.pdf",
        content_disposition_type="inline",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/admin/api/status")
def admin_status(request: Request):
    authenticated = _is_authenticated(request)
    return {
        "setup_required": _setup_required(),
        "authenticated": authenticated,
        "cv": _cv_info() if authenticated else None,
    }


@router.post("/admin/api/setup")
def admin_setup(body: PasswordBody, request: Request, response: Response):
    if len(body.password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Das Passwort muss mindestens {MIN_PASSWORD_LENGTH} Zeichen lang sein.",
        )
    if not _create_password(body.password):
        raise HTTPException(status_code=409, detail="Das Admin-Passwort wurde bereits eingerichtet.")
    _set_session_cookie(request, response)
    return {"status": "ok"}


@router.post("/admin/api/login")
def admin_login(body: PasswordBody, request: Request, response: Response):
    if _setup_required():
        raise HTTPException(status_code=409, detail="Es ist noch kein Passwort eingerichtet.")
    ip = _client_ip(request)
    _check_lockout(ip)
    if not _verify_password(body.password):
        _register_failure(ip)
        _check_lockout(ip)
        raise HTTPException(status_code=401, detail="Falsches Passwort.")
    _reset_failures(ip)
    _set_session_cookie(request, response)
    return {"status": "ok"}


@router.post("/admin/api/logout")
def admin_logout(response: Response):
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"status": "ok"}


@router.post("/admin/api/cv")
def admin_upload_cv(request: Request, file: UploadFile = File(...)):
    _require_auth(request)

    fd, tmp_path = tempfile.mkstemp(dir=DATA_DIR, suffix=".pdf.tmp")
    try:
        size = 0
        header = b""
        with os.fdopen(fd, "wb") as out:
            while chunk := file.file.read(1024 * 1024):
                if len(header) < 5:
                    header += chunk[: 5 - len(header)]
                size += len(chunk)
                if size > MAX_PDF_BYTES:
                    raise HTTPException(status_code=413, detail="Die Datei ist größer als 10 MB.")
                out.write(chunk)
        if not header.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="Die Datei ist kein gültiges PDF.")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, CV_FILE)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {"status": "ok", "cv": _cv_info()}
