"""
Zero Trust scoring engine
"""
from config import TRUST_HIGH_THRESHOLD, TRUST_WARNING_THRESHOLD, SIMILARITY_THRESHOLD

class TrustEngine:

    @staticmethod
    def calculate_trust_score(
        typing_similarity: float,
        device_trust: float = 0.9,
        session_stability: float = 0.9
    ) -> dict:
        """
        Calculate composite trust score using Zero Trust principles

        Args:
            typing_similarity: Raw similarity from ML model (0-1)
            device_trust: Trust based on device consistency (0-1)
            session_stability: Trust based on session age/behavior (0-1)

        Returns:
            Dictionary with trust score and decision
        """
        # Convert raw similarity to typing score
        # Boost scores above threshold, penalize below
        if typing_similarity >= SIMILARITY_THRESHOLD:
            typing_score = min(1.0, 0.7 + (typing_similarity - SIMILARITY_THRESHOLD) * 1.5)
        else:
            typing_score = typing_similarity * 0.9

        # Weighted combination
        trust_score = (
            0.6 * typing_score +
            0.2 * device_trust +
            0.2 * session_stability
        )

        # Clamp to [0, 1]
        trust_score = max(0.0, min(1.0, trust_score))

        # Make decision
        if trust_score > TRUST_HIGH_THRESHOLD:
            decision = "allow"
            message = "Access granted - identity verified"
        elif trust_score > TRUST_WARNING_THRESHOLD:
            decision = "warning"
            message = "Identity uncertain - please re-authenticate"
        else:
            decision = "terminate"
            message = "Session terminated - suspicious behavior detected"

        return {
            "trust_score": round(trust_score, 4),
            "typing_similarity": round(typing_similarity, 4),
            "typing_score": round(typing_score, 4),
            "device_trust": round(device_trust, 4),
            "session_stability": round(session_stability, 4),
            "decision": decision,
            "message": message
        }

    @staticmethod
    def calculate_device_trust(
        current_ip: str,
        current_ua: str,
        known_ip: str = None,
        known_ua: str = None
    ) -> float:
        """Calculate device trust based on consistency"""
        trust = 1.0

        if known_ip and current_ip != known_ip:
            trust -= 0.2

        if known_ua and current_ua != known_ua:
            trust -= 0.1

        return max(0.5, trust)

    @staticmethod
    def calculate_session_stability(session_age_minutes: float, event_count: int) -> float:
        """Calculate session stability based on behavior"""
        # New sessions are less stable
        if session_age_minutes < 1:
            age_factor = 0.7
        elif session_age_minutes < 5:
            age_factor = 0.85
        elif session_age_minutes < 30:
            age_factor = 0.95
        else:
            age_factor = 1.0

        # More events = more data = more stable
        if event_count < 3:
            event_factor = 0.8
        elif event_count < 10:
            event_factor = 0.9
        else:
            event_factor = 1.0

        return (age_factor + event_factor) / 2


# Global instance
trust_engine = TrustEngine()
