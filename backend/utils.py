"""
Utility functions
"""
import hashlib
import bcrypt
from jose import jwt, JWTError
from datetime import datetime, timedelta
from typing import Optional
from config import SECRET_KEY, ALGORITHM, ACCESS_TOKEN_EXPIRE_MINUTES

PASSWORD_SCHEME_PREFIX = "bcrypt_sha256$"


def _prehash_password(password: str) -> bytes:
    """Pre-hash password to bypass bcrypt 72-byte limitation safely."""
    return hashlib.sha256(password.encode("utf-8")).digest()

def hash_password(password: str) -> str:
    """Hash password using bcrypt with SHA-256 prehashing."""
    bcrypt_hash = bcrypt.hashpw(_prehash_password(password), bcrypt.gensalt()).decode("utf-8")
    return f"{PASSWORD_SCHEME_PREFIX}{bcrypt_hash}"

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password against current and legacy hash formats."""
    try:
        if hashed_password.startswith(PASSWORD_SCHEME_PREFIX):
            stored_hash = hashed_password[len(PASSWORD_SCHEME_PREFIX):]
            return bcrypt.checkpw(
                _prehash_password(plain_password),
                stored_hash.encode("utf-8")
            )

        if hashed_password.startswith("$2"):
            return bcrypt.checkpw(
                plain_password.encode("utf-8"),
                hashed_password.encode("utf-8")
            )

        return False
    except Exception:
        return False

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create JWT access token"""
    to_encode = data.copy()

    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)

    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

    return encoded_jwt

def decode_access_token(token: str) -> Optional[dict]:
    """Decode and verify JWT token"""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except JWTError:
        return None
