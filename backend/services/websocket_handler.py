"""
WebSocket handler for real-time keystroke authentication
"""
import json
from fastapi import WebSocket, WebSocketDisconnect
from typing import Dict, List
from datetime import datetime

from services.auth import AuthService
from services.inference import inference_service
from services.trust import trust_engine
from config import MIN_KEYSTROKES_FOR_AUTH

class ConnectionManager:
    """Manage active WebSocket connections"""

    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.session_data: Dict[str, dict] = {}

    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections[session_id] = websocket
        self.session_data[session_id] = {
            "keystroke_buffer": [],
            "event_count": 0,
            "connected_at": datetime.now()
        }

    def disconnect(self, session_id: str):
        if session_id in self.active_connections:
            del self.active_connections[session_id]
        if session_id in self.session_data:
            del self.session_data[session_id]

    async def send_json(self, session_id: str, data: dict):
        if session_id in self.active_connections:
            await self.active_connections[session_id].send_json(data)


# Global connection manager
manager = ConnectionManager()


async def handle_websocket(websocket: WebSocket):
    """Main WebSocket handler"""

    session_id = None
    user_id = None
    profile_vector = None

    try:
        # Accept connection temporarily
        await websocket.accept()

        while True:
            # Receive message
            data = await websocket.receive_text()
            message = json.loads(data)
            msg_type = message.get("type")

            # ==========================================
            # INIT: Validate session and load profile
            # ==========================================
            if msg_type == "init":
                session_id = message.get("session_id")

                # Validate session
                session_info = AuthService.validate_session(session_id)

                if not session_info:
                    await websocket.send_json({
                        "type": "error",
                        "message": "Invalid or expired session"
                    })
                    await websocket.close()
                    return

                user_id = session_info["user_id"]

                # Load user profile
                profile_vector = AuthService.get_user_profile(user_id)

                # Store connection data
                manager.session_data[session_id] = {
                    "keystroke_buffer": [],
                    "event_count": 0,
                    "connected_at": datetime.now()
                }
                manager.active_connections[session_id] = websocket

                # Send ready message
                await websocket.send_json({
                    "type": "ready",
                    "user_id": user_id,
                    "has_profile": profile_vector is not None and sum(profile_vector) != 0
                })

            # ==========================================
            # KEYSTROKES: Process typing data
            # ==========================================
            elif msg_type == "keystrokes":
                if not session_id or not user_id:
                    await websocket.send_json({
                        "type": "error",
                        "message": "Session not initialized"
                    })
                    continue

                events = message.get("events", [])

                # Add to buffer
                session_data = manager.session_data.get(session_id, {})
                buffer = session_data.get("keystroke_buffer", [])
                buffer.extend(events)

                # Check if we have enough keystrokes
                if len(buffer) >= MIN_KEYSTROKES_FOR_AUTH:
                    # Check if profile exists
                    if profile_vector is None or sum(profile_vector) == 0:
                        # No profile yet - create one from this batch
                        new_profile = inference_service.create_profile_from_samples([buffer])
                        AuthService.update_user_profile(user_id, new_profile, is_enrollment=True)
                        profile_vector = new_profile

                        await websocket.send_json({
                            "type": "profile_created",
                            "message": "Typing profile created"
                        })
                    else:
                        # Compute similarity
                        similarity = inference_service.compute_similarity(buffer, profile_vector)

                        # Calculate trust score
                        session_age = (datetime.now() - session_data["connected_at"]).total_seconds() / 60
                        event_count = session_data["event_count"] + 1

                        trust_result = trust_engine.calculate_trust_score(
                            typing_similarity=similarity,
                            device_trust=0.9,
                            session_stability=trust_engine.calculate_session_stability(session_age, event_count)
                        )

                        # Update session
                        status = None
                        if trust_result["decision"] == "terminate":
                            status = "terminated"
                        elif trust_result["decision"] == "warning":
                            status = "warning"

                        AuthService.update_session_trust(
                            session_id,
                            trust_result["trust_score"],
                            status
                        )

                        # Log event
                        AuthService.log_trust_event(
                            session_id,
                            similarity,
                            trust_result["trust_score"],
                            trust_result["decision"]
                        )

                        # Update session data
                        session_data["event_count"] = event_count

                        # Send result
                        await websocket.send_json({
                            "type": "trust_update",
                            **trust_result
                        })

                        # Handle termination
                        if trust_result["decision"] == "terminate":
                            await websocket.send_json({
                                "type": "terminated",
                                "message": trust_result["message"]
                            })
                            manager.disconnect(session_id)
                            await websocket.close()
                            return

                    # Clear buffer but keep some overlap
                    buffer = buffer[-10:]

                # Update buffer
                if session_id in manager.session_data:
                    manager.session_data[session_id]["keystroke_buffer"] = buffer

            # ==========================================
            # ENROLL: Direct enrollment from registration
            # ==========================================
            elif msg_type == "enroll":
                if not session_id or not user_id:
                    await websocket.send_json({
                        "type": "error",
                        "message": "Session not initialized"
                    })
                    continue

                samples = message.get("samples", [])

                if samples:
                    # Create profile from samples
                    profile_vector = inference_service.create_profile_from_samples(samples)
                    sample_count = AuthService.update_user_profile(user_id, profile_vector, is_enrollment=True)

                    await websocket.send_json({
                        "type": "enrolled",
                        "message": f"Profile created with {len(samples)} samples",
                        "sample_count": sample_count
                    })

            # ==========================================
            # PING: Heartbeat
            # ==========================================
            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        print(f"[WebSocket] Client disconnected: {session_id}")
        if session_id:
            manager.disconnect(session_id)

    except Exception as e:
        print(f"[WebSocket] Error: {e}")
        if session_id:
            manager.disconnect(session_id)
        try:
            await websocket.close()
        except:
            pass
