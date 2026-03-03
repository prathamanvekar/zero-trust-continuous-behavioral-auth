"""
FastAPI Main Application
Zero Trust Behavioral Authentication System
"""
import sys
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, WebSocket, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from database import init_db
from models import UserRegister, UserLogin, LogoutRequest, ReAuthRequest, AuthResponse, EnrollmentRequest, ProfileResponse
from services.auth import AuthService
from services.inference import inference_service
from services.websocket_handler import handle_websocket

# Initialize app
app = FastAPI(
    title="Zero Trust Behavioral Authentication",
    description="Continuous authentication using keystroke dynamics",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# HTTP ENDPOINTS
# ==========================================

@app.get("/")
async def root():
    return {"message": "Zero Trust Behavioral Auth API", "status": "running"}

@app.post("/api/register", response_model=AuthResponse)
async def register(user: UserRegister):
    """Register a new user"""
    if user.password != user.confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match")

    if len(user.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")

    try:
        result = AuthService.register(user.email, user.password)
        return AuthResponse(
            success=True,
            message="User registered successfully"
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/login", response_model=AuthResponse)
async def login(user: UserLogin):
    """Login and create session"""
    try:
        result = AuthService.login(user.email, user.password)
        return AuthResponse(
            success=True,
            message="Login successful",
            session_id=result["session_id"],
            token=result["token"]
        )
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e))

@app.post("/api/logout", response_model=AuthResponse)
async def logout(request: LogoutRequest):
    """Logout and invalidate session"""
    AuthService.logout(request.session_id)
    return AuthResponse(
        success=True,
        message="Logged out successfully"
    )

@app.post("/api/re-auth", response_model=AuthResponse)
async def re_auth(request: ReAuthRequest):
    """Re-authenticate within existing session"""
    is_valid = AuthService.reauthenticate(request.email, request.password, request.session_id)
    if not is_valid:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    return AuthResponse(
        success=True,
        message="Identity verified"
    )

@app.post("/api/enroll", response_model=ProfileResponse)
async def enroll(request: EnrollmentRequest):
    """Enroll typing profile from registration samples"""
    # Validate session
    session_info = AuthService.validate_session(request.session_id)
    if not session_info:
        raise HTTPException(status_code=401, detail="Invalid session")

    user_id = session_info["user_id"]

    # Convert keystroke events to list format
    samples = []
    for sample in request.keystrokes:
        events = [{"key": e.key, "keydown": e.keydown, "keyup": e.keyup} for e in sample]
        samples.append(events)

    # Create profile
    if samples:
        profile_vector = inference_service.create_profile_from_samples(samples)
        sample_count = AuthService.update_user_profile(user_id, profile_vector, is_enrollment=True)

        return ProfileResponse(
            success=True,
            message=f"Profile created with {len(samples)} samples",
            sample_count=sample_count
        )
    else:
        raise HTTPException(status_code=400, detail="No keystroke samples provided")

@app.get("/api/session/{session_id}")
async def get_session(session_id: str):
    """Get session information"""
    session_info = AuthService.validate_session(session_id)
    if not session_info:
        raise HTTPException(status_code=404, detail="Session not found")
    return session_info

@app.get("/api/logs/{session_id}")
async def get_trust_logs(session_id: str, limit: int = 100):
    """Get trust logs for dashboard"""
    logs = AuthService.get_trust_logs(session_id, limit)
    return {"logs": logs}

@app.get("/api/logs/latest/{email}")
async def get_latest_user_logs(email: str, limit: int = 100):
    """Get latest session logs for a user by email"""
    result = AuthService.get_latest_session_logs_by_email(email, limit)
    return result

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": inference_service.model is not None
    }

# ==========================================
# WEBSOCKET ENDPOINT
# ==========================================

@app.websocket("/ws/auth")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time authentication"""
    await handle_websocket(websocket)

# ==========================================
# STARTUP
# ==========================================

@app.on_event("startup")
async def startup_event():
    print("=" * 60)
    print("Zero Trust Behavioral Authentication System")
    print("=" * 60)
    print("✓ Database initialized")
    print(f"✓ ML Model loaded: {inference_service.model is not None}")
    print("✓ Server ready")
    print("=" * 60)
