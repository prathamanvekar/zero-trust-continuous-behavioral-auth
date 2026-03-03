/**
 * Dashboard Module
 * Handles trust score display and updates
 */

class Dashboard {
    constructor() {
        this.trustScoreEl = null;
        this.typingSimilarityEl = null;
        this.sessionStatusEl = null;
        this.logsTableEl = null;
        this.logs = [];
    }

    /**
     * Initialize dashboard elements
     */
    init() {
        this.trustScoreEl = document.getElementById('trustScore');
        this.typingSimilarityEl = document.getElementById('typingSimilarity');
        this.sessionStatusEl = document.getElementById('sessionStatus');
        this.statusDotEl = document.getElementById('statusDot');
        this.logsTableEl = document.getElementById('logsTable');
        this.deviceTrustEl = document.getElementById('deviceTrust');
        this.sessionStabilityEl = document.getElementById('sessionStability');
    }

    /**
     * Update trust score display
     */
    updateTrustScore(data) {
        // Update main score
        if (this.trustScoreEl) {
            const score = Math.round(data.trust_score * 100);
            this.trustScoreEl.textContent = score;

            // Update color class
            this.trustScoreEl.className = 'trust-score-value';
            if (score > 70) {
                this.trustScoreEl.classList.add('high');
            } else if (score > 40) {
                this.trustScoreEl.classList.add('medium');
            } else {
                this.trustScoreEl.classList.add('low');
            }
        }

        // Update typing similarity
        if (this.typingSimilarityEl) {
            this.typingSimilarityEl.textContent =
                (data.typing_similarity * 100).toFixed(1) + '%';
        }

        // Update device trust
        if (this.deviceTrustEl) {
            this.deviceTrustEl.textContent =
                (data.device_trust * 100).toFixed(1) + '%';
        }

        // Update session stability
        if (this.sessionStabilityEl) {
            this.sessionStabilityEl.textContent =
                (data.session_stability * 100).toFixed(1) + '%';
        }

        // Update status
        this.updateStatus(data.decision);

        // Add to logs
        this.addLog(data);
    }

    /**
     * Update session status
     */
    updateStatus(decision) {
        if (!this.sessionStatusEl || !this.statusDotEl) return;

        this.statusDotEl.className = 'status-dot';

        switch (decision) {
            case 'allow':
                this.sessionStatusEl.textContent = 'Active - Trusted';
                this.statusDotEl.classList.add('active');
                break;
            case 'warning':
                this.sessionStatusEl.textContent = 'Warning - Verify Identity';
                this.statusDotEl.classList.add('warning');
                break;
            case 'terminate':
                this.sessionStatusEl.textContent = 'Terminated';
                this.statusDotEl.classList.add('terminated');
                break;
        }
    }

    /**
     * Add log entry
     */
    addLog(data) {
        const log = {
            timestamp: new Date().toLocaleTimeString(),
            similarity: (data.typing_similarity * 100).toFixed(1),
            trustScore: (data.trust_score * 100).toFixed(0),
            decision: data.decision
        };

        this.logs.unshift(log);

        // Keep only last 20 logs
        if (this.logs.length > 20) {
            this.logs = this.logs.slice(0, 20);
        }

        this.renderLogs();
    }

    /**
     * Render logs table
     */
    renderLogs() {
        if (!this.logsTableEl) return;

        const tbody = this.logsTableEl.querySelector('tbody');
        if (!tbody) return;

        tbody.innerHTML = this.logs.map(log => `
            <tr>
                <td>${log.timestamp}</td>
                <td>${log.similarity}%</td>
                <td>${log.trustScore}%</td>
                <td>
                    <span class="badge badge-${this.getBadgeClass(log.decision)}">
                        ${log.decision.toUpperCase()}
                    </span>
                </td>
            </tr>
        `).join('');
    }

    /**
     * Get badge class for decision
     */
    getBadgeClass(decision) {
        switch (decision) {
            case 'allow': return 'success';
            case 'warning': return 'warning';
            case 'terminate': return 'danger';
            default: return 'secondary';
        }
    }
}

// Export singleton
const dashboard = new Dashboard();
