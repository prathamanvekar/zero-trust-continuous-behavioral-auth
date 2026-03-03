/**
 * Keystroke Capture Module
 * Captures keydown/keyup events with timestamps
 */

class KeystrokeCapture {
    constructor() {
        this.events = [];
        this.isCapturing = false;
        this.onBatchReady = null;
        this.batchSize = 50;
        this.targetElement = null;
    }

    /**
     * Start capturing keystrokes on a target element
     */
    startCapture(element, onBatchReady) {
        this.targetElement = element;
        this.onBatchReady = onBatchReady;
        this.isCapturing = true;
        this.events = [];

        // Bind handlers
        this._keydownHandler = this._handleKeydown.bind(this);
        this._keyupHandler = this._handleKeyup.bind(this);

        element.addEventListener('keydown', this._keydownHandler);
        element.addEventListener('keyup', this._keyupHandler);

        console.log('[KeystrokeCapture] Started capturing');
    }

    /**
     * Stop capturing
     */
    stopCapture() {
        if (this.targetElement) {
            this.targetElement.removeEventListener('keydown', this._keydownHandler);
            this.targetElement.removeEventListener('keyup', this._keyupHandler);
        }
        this.isCapturing = false;
        console.log('[KeystrokeCapture] Stopped capturing');
    }

    /**
     * Handle keydown event
     */
    _handleKeydown(event) {
        if (!this.isCapturing) return;

        // Ignore modifier keys alone
        if (['Shift', 'Control', 'Alt', 'Meta'].includes(event.key)) {
            return;
        }

        const timestamp = performance.now();

        // Check if key is already pressed (held down)
        const existingEvent = this.events.find(
            e => e.key === event.key && e.keyup === null
        );

        if (!existingEvent) {
            this.events.push({
                key: event.key,
                code: event.code,
                keydown: timestamp,
                keyup: null
            });
        }
    }

    /**
     * Handle keyup event
     */
    _handleKeyup(event) {
        if (!this.isCapturing) return;

        if (['Shift', 'Control', 'Alt', 'Meta'].includes(event.key)) {
            return;
        }

        const timestamp = performance.now();

        // Find matching keydown
        const eventIndex = this.events.findIndex(
            e => e.key === event.key && e.keyup === null
        );

        if (eventIndex !== -1) {
            this.events[eventIndex].keyup = timestamp;

            // Check if we have enough events for a batch
            const completeEvents = this.events.filter(e => e.keyup !== null);
            if (completeEvents.length >= this.batchSize) {
                this._sendBatch(completeEvents);
            }
        }
    }

    /**
     * Send batch to callback
     */
    _sendBatch(completeEvents) {
        const batch = completeEvents.slice(0, this.batchSize).map(e => ({
            key: e.key,
            keydown: e.keydown,
            keyup: e.keyup
        }));

        // Remove sent events from buffer
        this.events = this.events.slice(this.batchSize);

        if (this.onBatchReady) {
            this.onBatchReady(batch);
        }

        console.log(`[KeystrokeCapture] Batch sent: ${batch.length} events`);
    }

    /**
     * Get current buffer for enrollment
     */
    getBuffer() {
        return this.events.filter(e => e.keyup !== null).map(e => ({
            key: e.key,
            keydown: e.keydown,
            keyup: e.keyup
        }));
    }

    /**
     * Clear buffer
     */
    clearBuffer() {
        this.events = [];
    }

    /**
     * Get buffer length (complete events only)
     */
    getBufferLength() {
        return this.events.filter(e => e.keyup !== null).length;
    }
}

// Export singleton
const keystrokeCapture = new KeystrokeCapture();
