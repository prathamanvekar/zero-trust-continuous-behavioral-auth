"""
Authentication service
"""
import secrets
import json
from datetime import datetime
from database import get_db
from utils import hash_password, verify_password, create_access_token

class AuthService:

    @staticmethod
    def register(email: str, password: str) -> dict:
        """Register a new user"""
        conn = get_db()
        cursor = conn.cursor()

        # Check if email exists
        cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
        if cursor.fetchone():
            conn.close()
            raise ValueError("Email already registered")

        # Create user
        password_hash = hash_password(password)
        cursor.execute(
            "INSERT INTO users (email, password_hash) VALUES (?, ?)",
            (email, password_hash)
        )
        user_id = cursor.lastrowid

        # Create empty typing profile
        empty_profile = json.dumps([0.0] * 31)
        cursor.execute(
            "INSERT INTO typing_profiles (user_id, profile_vector, sample_count) VALUES (?, ?, ?)",
            (user_id, empty_profile, 0)
        )

        conn.commit()
        conn.close()

        return {"user_id": user_id, "email": email}

    @staticmethod
    def login(email: str, password: str) -> dict:
        """Login user and create session"""
        conn = get_db()
        cursor = conn.cursor()

        # Find user
        cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
        row = cursor.fetchone()

        if not row:
            conn.close()
            raise ValueError("Invalid email or password")

        # Verify password
        if not verify_password(password, row['password_hash']):
            conn.close()
            raise ValueError("Invalid email or password")

        user_id = row['id']

        # Create session
        session_id = secrets.token_hex(16)
        cursor.execute(
            "INSERT INTO sessions (id, user_id, status) VALUES (?, ?, ?)",
            (session_id, user_id, 'active')
        )

        # Create JWT token
        token = create_access_token(data={"sub": email, "user_id": user_id})

        conn.commit()
        conn.close()

        return {
            "user_id": user_id,
            "session_id": session_id,
            "token": token
        }

    @staticmethod
    def reauthenticate(email: str, password: str, session_id: str) -> bool:
        """Verify credentials and keep existing session active"""
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute("SELECT id, password_hash FROM users WHERE email = ?", (email,))
        user_row = cursor.fetchone()

        if not user_row or not verify_password(password, user_row['password_hash']):
            conn.close()
            return False

        cursor.execute(
            "SELECT id FROM sessions WHERE id = ? AND user_id = ?",
            (session_id, user_row['id'])
        )
        session_row = cursor.fetchone()

        if not session_row:
            conn.close()
            return False

        cursor.execute(
            "UPDATE sessions SET status = 'active', last_seen = CURRENT_TIMESTAMP WHERE id = ?",
            (session_id,)
        )

        conn.commit()
        conn.close()
        return True

    @staticmethod
    def logout(session_id: str) -> bool:
        """Invalidate an active session"""
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute(
            "UPDATE sessions SET status = ?, last_seen = CURRENT_TIMESTAMP WHERE id = ? AND status = 'active'",
            ('terminated', session_id)
        )

        updated = cursor.rowcount > 0
        conn.commit()
        conn.close()

        return updated

    @staticmethod
    def get_user_profile(user_id: int) -> list:
        """Get user's typing profile vector"""
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute(
            "SELECT profile_vector FROM typing_profiles WHERE user_id = ?",
            (user_id,)
        )
        row = cursor.fetchone()
        conn.close()

        if row:
            return json.loads(row['profile_vector'])
        return None

    @staticmethod
    def update_user_profile(user_id: int, new_vector: list, is_enrollment: bool = False) -> int:
        """Update user's typing profile"""
        import numpy as np

        conn = get_db()
        cursor = conn.cursor()

        # Get current profile
        cursor.execute(
            "SELECT profile_vector, sample_count FROM typing_profiles WHERE user_id = ?",
            (user_id,)
        )
        row = cursor.fetchone()

        if row:
            current_vector = np.array(json.loads(row['profile_vector']))
            sample_count = row['sample_count']

            new_vector = np.array(new_vector)

            if sample_count == 0 or is_enrollment:
                # First profile or enrollment - use new vector directly
                updated_vector = new_vector
            else:
                # Running average for continuous adaptation
                alpha = 0.1  # Learning rate
                updated_vector = (1 - alpha) * current_vector + alpha * new_vector

            sample_count += 1

            cursor.execute(
                """UPDATE typing_profiles
                   SET profile_vector = ?, sample_count = ?, updated_at = CURRENT_TIMESTAMP
                   WHERE user_id = ?""",
                (json.dumps(updated_vector.tolist()), sample_count, user_id)
            )
        else:
            # Create new profile
            cursor.execute(
                "INSERT INTO typing_profiles (user_id, profile_vector, sample_count) VALUES (?, ?, ?)",
                (user_id, json.dumps(new_vector), 1)
            )
            sample_count = 1

        conn.commit()
        conn.close()

        return sample_count

    @staticmethod
    def validate_session(session_id: str) -> dict:
        """Validate session and return user info"""
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM sessions WHERE id = ? AND status = 'active'",
            (session_id,)
        )
        row = cursor.fetchone()

        if not row:
            conn.close()
            return None

        # Update last seen
        cursor.execute(
            "UPDATE sessions SET last_seen = CURRENT_TIMESTAMP WHERE id = ?",
            (session_id,)
        )
        conn.commit()
        conn.close()

        return {
            "session_id": row['id'],
            "user_id": row['user_id'],
            "trust_score": row['trust_score'],
            "status": row['status']
        }

    @staticmethod
    def update_session_trust(session_id: str, trust_score: float, status: str = None):
        """Update session trust score"""
        conn = get_db()
        cursor = conn.cursor()

        if status:
            cursor.execute(
                "UPDATE sessions SET trust_score = ?, status = ?, last_seen = CURRENT_TIMESTAMP WHERE id = ?",
                (trust_score, status, session_id)
            )
        else:
            cursor.execute(
                "UPDATE sessions SET trust_score = ?, last_seen = CURRENT_TIMESTAMP WHERE id = ?",
                (trust_score, session_id)
            )

        conn.commit()
        conn.close()

    @staticmethod
    def log_trust_event(session_id: str, similarity: float, trust_score: float, decision: str):
        """Log trust score event"""
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO trust_logs (session_id, typing_similarity, trust_score, decision) VALUES (?, ?, ?, ?)",
            (session_id, similarity, trust_score, decision)
        )

        conn.commit()
        conn.close()

    @staticmethod
    def get_trust_logs(session_id: str, limit: int = 100) -> list:
        """Get recent trust logs for a session"""
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute(
            """SELECT typing_similarity, trust_score, decision, created_at
               FROM trust_logs
               WHERE session_id = ?
               ORDER BY id ASC
               LIMIT ?""",
            (session_id, limit)
        )
        rows = cursor.fetchall()
        conn.close()

        return [
            {
                "typing_similarity": row["typing_similarity"],
                "trust_score": row["trust_score"],
                "decision": row["decision"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    @staticmethod
    def get_latest_session_logs_by_email(email: str, limit: int = 100) -> dict:
        """Get latest session that has trust logs for a user"""
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
        user_row = cursor.fetchone()
        if not user_row:
            conn.close()
            return {"session_id": None, "logs": []}

        cursor.execute(
            """SELECT s.id as session_id
               FROM sessions s
               JOIN trust_logs t ON t.session_id = s.id
               WHERE s.user_id = ?
               GROUP BY s.id
               ORDER BY MAX(t.id) DESC
               LIMIT 1""",
            (user_row['id'],)
        )
        row = cursor.fetchone()
        if not row:
            conn.close()
            return {"session_id": None, "logs": []}

        session_id = row['session_id']

        cursor.execute(
            """SELECT typing_similarity, trust_score, decision, created_at
               FROM trust_logs
               WHERE session_id = ?
               ORDER BY id ASC
               LIMIT ?""",
            (session_id, limit)
        )
        rows = cursor.fetchall()
        conn.close()

        return {
            "session_id": session_id,
            "logs": [
                {
                    "typing_similarity": item["typing_similarity"],
                    "trust_score": item["trust_score"],
                    "decision": item["decision"],
                    "created_at": item["created_at"],
                }
                for item in rows
            ]
        }
