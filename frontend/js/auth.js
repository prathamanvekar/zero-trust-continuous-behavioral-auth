/**
 * Authentication Module
 * Handles register, login, session management
 */

const API_BASE = "http://localhost:8000/api";

const Auth = {
  /**
   * Register new user
   */
  async register(email, password, confirmPassword) {
    const response = await fetch(`${API_BASE}/register`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        email,
        password,
        confirm_password: confirmPassword,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Registration failed");
    }

    return data;
  },

  /**
   * Login user
   */
  async login(email, password) {
    const response = await fetch(`${API_BASE}/login`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ email, password }),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Login failed");
    }

    // Store session
    localStorage.setItem("session_id", data.session_id);
    localStorage.setItem("token", data.token);
    localStorage.setItem("user_email", email);

    return data;
  },

  /**
   * Clear local session data
   */
  clearSession() {
    localStorage.removeItem("session_id");
    localStorage.removeItem("token");
    localStorage.removeItem("user_email");
  },

  /**
   * Logout
   */
  async logout(redirectPath = "login.html") {
    const sessionId = localStorage.getItem("session_id");

    try {
      if (sessionId) {
        await fetch(`${API_BASE}/logout`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${localStorage.getItem("token")}`,
          },
          body: JSON.stringify({
            session_id: sessionId,
          }),
        });
      }
    } catch (_) {
      // Always clear client session even if API call fails
    }

    this.clearSession();
    window.location.href = redirectPath;
  },

  /**
   * Check if user is logged in
   */
  isLoggedIn() {
    return !!localStorage.getItem("session_id");
  },

  /**
   * Get session ID
   */
  getSessionId() {
    return localStorage.getItem("session_id");
  },

  /**
   * Get user email
   */
  getUserEmail() {
    return localStorage.getItem("user_email");
  },

  /**
   * Enroll typing profile
   */
  async enrollProfile(sessionId, keystrokeData) {
    const response = await fetch(`${API_BASE}/enroll`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${localStorage.getItem("token")}`,
      },
      body: JSON.stringify({
        session_id: sessionId,
        keystrokes: keystrokeData,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Enrollment failed");
    }

    return data;
  },

  /**
   * Get trust logs for dashboard
   */
  async getTrustLogs(sessionId) {
    const response = await fetch(`${API_BASE}/logs/${sessionId}`, {
      headers: {
        Authorization: `Bearer ${localStorage.getItem("token")}`,
      },
    });

    if (!response.ok) {
      throw new Error("Failed to fetch logs");
    }

    return await response.json();
  },

  async getLatestUserTrustLogs(email) {
    const response = await fetch(
      `${API_BASE}/logs/latest/${encodeURIComponent(email)}`,
      {
        headers: {
          Authorization: `Bearer ${localStorage.getItem("token")}`,
        },
      },
    );

    if (!response.ok) {
      throw new Error("Failed to fetch latest logs");
    }

    return await response.json();
  },

  async reAuthenticate(email, password, sessionId) {
    const response = await fetch(`${API_BASE}/re-auth`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        email,
        password,
        session_id: sessionId,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Re-authentication failed");
    }

    return data;
  },
};
