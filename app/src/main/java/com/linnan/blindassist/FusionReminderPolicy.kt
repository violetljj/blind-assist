package com.linnan.blindassist

/** The fusion demo's reminder clock. An event is a request, not proof of audible speech. */
internal class FusionReminderPolicy(var repeatMs: Long = 6_000L) {
    private var lastAlertMs = -1L
    private var lastKind = 0
    private var quietSinceMs = -1L

    fun due(nowMs: Long, head: Boolean, body: Boolean): Boolean {
        if (!head && !body) {
            if (quietSinceMs < 0) quietSinceMs = nowMs
            if (nowMs - quietSinceMs >= 1_000) reset()
            return false
        }
        quietSinceMs = -1
        val kind = (if (head) 1 else 0) + (if (body) 2 else 0)
        if (lastAlertMs >= 0 && nowMs - lastAlertMs < repeatMs &&
            (kind == lastKind || nowMs - lastAlertMs < 1_500)) return false
        lastAlertMs = nowMs
        lastKind = kind
        return true
    }

    fun reset() {
        lastAlertMs = -1
        lastKind = 0
        quietSinceMs = -1
    }
}
