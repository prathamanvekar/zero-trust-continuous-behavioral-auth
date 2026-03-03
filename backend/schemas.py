"""
Pydantic models for API validation
"""
from pydantic import BaseModel, EmailStr
from typing import List, Optional


class UserRegister(BaseModel):
    email: EmailStr
    password: str
    confirm_password: str


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class KeystrokeEvent(BaseModel):
    key: str
    keydown: float
    keyup: float


class KeystrokeBatch(BaseModel):
    events: List[KeystrokeEvent]
    session_id: str
    user_agent: str
    ip_address: str


class AuthResponse(BaseModel):
    success: bool
    message: str
    session_id: Optional[str] = None


class TrustUpdate(BaseModel):
    typing_similarity: float
    trust_score: float
    decision: str  # allow, warning, terminate
    message: str
