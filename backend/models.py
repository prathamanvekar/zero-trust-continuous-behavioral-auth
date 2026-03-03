"""
Pydantic models for request/response validation
"""
from pydantic import BaseModel, EmailStr
from typing import List, Optional
from datetime import datetime

# ==========================================
# Request Models
# ==========================================

class UserRegister(BaseModel):
    email: EmailStr
    password: str
    confirm_password: str

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class LogoutRequest(BaseModel):
    session_id: str

class ReAuthRequest(BaseModel):
    email: EmailStr
    password: str
    session_id: str

class KeystrokeEvent(BaseModel):
    key: str
    keydown: float
    keyup: float

class EnrollmentRequest(BaseModel):
    session_id: str
    keystrokes: List[List[KeystrokeEvent]]

# ==========================================
# Response Models
# ==========================================

class AuthResponse(BaseModel):
    success: bool
    message: str
    session_id: Optional[str] = None
    token: Optional[str] = None

class TrustResponse(BaseModel):
    trust_score: float
    typing_similarity: float
    typing_score: float
    device_trust: float
    session_stability: float
    decision: str
    message: str

class ProfileResponse(BaseModel):
    success: bool
    message: str
    sample_count: Optional[int] = None

# ==========================================
# Database Row Models
# ==========================================

class UserDB:
    def __init__(self, row):
        self.id = row['id']
        self.email = row['email']
        self.password_hash = row['password_hash']
        self.created_at = row['created_at']

class SessionDB:
    def __init__(self, row):
        self.id = row['id']
        self.user_id = row['user_id']
        self.created_at = row['created_at']
        self.last_seen = row['last_seen']
        self.trust_score = row['trust_score']
        self.status = row['status']
