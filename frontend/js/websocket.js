/**
 * WebSocket Manager
 * Handles real-time connection with backend
 */

class WebSocketManager {
  constructor() {
    this.socket = null;
    this.sessionId = null;
    this.isConnected = false;
    this.reconnectAttempts = 0;
    this.maxReconnectAttempts = 5;
    this.shouldReconnect = true;
    this.intentionalClose = false;
    this.reconnectTimer = null;

    // Callbacks
    this.onTrustUpdate = null;
    this.onWarning = null;
    this.onTerminated = null;
    this.onConnectionChange = null;
    this.onInvalidSession = null;
    this.onProfileCreated = null;
  }

  /**
   * Connect to WebSocket server
   */
  connect(sessionId) {
    if (!sessionId) {
      console.error("[WebSocket] Missing session ID");
      return;
    }

    this.sessionId = sessionId;
    this.shouldReconnect = true;
    this.intentionalClose = false;

    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }

    const wsUrl = `ws://localhost:8000/ws/auth`;

    console.log("[WebSocket] Connecting to:", wsUrl);

    this.socket = new WebSocket(wsUrl);

    this.socket.onopen = () => {
      console.log("[WebSocket] Connected");
      this.isConnected = true;
      this.reconnectAttempts = 0;

      // Initialize session
      this.send({
        type: "init",
        session_id: sessionId,
      });

      if (this.onConnectionChange) {
        this.onConnectionChange(true);
      }
    };

    this.socket.onmessage = (event) => {
      const data = JSON.parse(event.data);
      this._handleMessage(data);
    };

    this.socket.onclose = () => {
      console.log("[WebSocket] Disconnected");
      this.isConnected = false;

      if (this.onConnectionChange) {
        this.onConnectionChange(false);
      }

      if (!this.intentionalClose && this.shouldReconnect) {
        this._attemptReconnect();
      }
    };

    this.socket.onerror = (error) => {
      console.error("[WebSocket] Error:", error);
    };
  }

  /**
   * Handle incoming messages
   */
  _handleMessage(data) {
    console.log("[WebSocket] Received:", data);

    switch (data.type) {
      case "ready":
        console.log("[WebSocket] Session ready, user:", data.user_id);
        break;

      case "trust_update":
        if (this.onTrustUpdate) {
          this.onTrustUpdate(data);
        }

        // Handle warning
        if (data.decision === "warning" && this.onWarning) {
          this.onWarning(data);
        }
        break;

      case "terminated":
        console.log("[WebSocket] Session terminated");
        if (this.onTerminated) {
          this.onTerminated(data);
        }
        this.disconnect({ reconnect: false });
        break;

      case "pong":
        // Heartbeat response
        break;

      case "error":
        console.error("[WebSocket] Server error:", data.message);
        if (
          String(data.message || "")
            .toLowerCase()
            .includes("invalid or expired session")
        ) {
          this.shouldReconnect = false;
          if (this.onInvalidSession) {
            this.onInvalidSession(data);
          }
        }
        break;
      case "profile_created":
        if (this.onProfileCreated) {
          this.onProfileCreated(data);
        }
        break;
    }
  }

  /**
   * Send keystroke batch
   */
  sendKeystrokes(events) {
    if (!this.isConnected) {
      console.warn("[WebSocket] Not connected, cannot send keystrokes");
      return;
    }

    this.send({
      type: "keystrokes",
      events: events,
    });
  }

  /**
   * Send generic message
   */
  send(data) {
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify(data));
    }
  }

  /**
   * Start heartbeat
   */
  startHeartbeat(interval = 30000) {
    this.heartbeatInterval = setInterval(() => {
      if (this.isConnected) {
        this.send({ type: "ping" });
      }
    }, interval);
  }

  /**
   * Attempt reconnection
   */
  _attemptReconnect() {
    if (this.reconnectAttempts >= this.maxReconnectAttempts) {
      console.error("[WebSocket] Max reconnection attempts reached");
      return;
    }

    this.reconnectAttempts++;
    const delay = Math.min(1000 * Math.pow(2, this.reconnectAttempts), 30000);

    console.log(
      `[WebSocket] Reconnecting in ${delay}ms (attempt ${this.reconnectAttempts})`,
    );

    this.reconnectTimer = setTimeout(() => {
      if (!this.isConnected && this.sessionId) {
        this.connect(this.sessionId);
      }
    }, delay);
  }

  /**
   * Disconnect
   */
  disconnect(options = {}) {
    const reconnect = options.reconnect === true;

    this.shouldReconnect = reconnect;
    this.intentionalClose = true;

    if (this.heartbeatInterval) {
      clearInterval(this.heartbeatInterval);
    }

    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }

    if (this.socket) {
      this.socket.close();
      this.socket = null;
    }

    this.isConnected = false;
    this.sessionId = null;
  }
}

// Export singleton
const wsManager = new WebSocketManager();
