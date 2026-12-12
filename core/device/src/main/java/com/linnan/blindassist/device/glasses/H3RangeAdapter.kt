package com.linnan.blindassist.device.glasses

import com.linnan.blindassist.capture.CnhCaptureRecord
import com.linnan.blindassist.risk.DemoTofCell
import com.linnan.blindassist.risk.DemoTofDecision
import com.linnan.blindassist.risk.TofCorridorDemo
import org.json.JSONObject

/** H3 ms is post-read device uptime, NOT an exposure stamp or a phone-clock mapping. */
internal class H3RangeAdapter {
    private var boot: String? = null
    private var previousSequence: Long? = null
    private var previousDeviceMs: Long? = null

    fun accept(record: CnhCaptureRecord, nowNs: Long): H3RangeSample? {
        if (record.kind == "boot" || record.kind == "transport_connection") {
            val nextBoot = runCatching { JSONObject(record.rawLine.toString(Charsets.UTF_8))
                .getString("boot_id").takeIf { it.isNotBlank() } }.getOrNull()
            if (nextBoot != boot) {
                boot = nextBoot; previousSequence = null; previousDeviceMs = null
            }
            return null
        }
        val frame = record.frame ?: return null
        val currentBoot = boot ?: return null
        if (nowNs < record.hostReceivedMonotonicNs ||
            nowNs - record.hostReceivedMonotonicNs > HardwareWifiFreshness.MAX_AGE_MS * 1_000_000L) return null
        if (record.issues.any { !it.startsWith("sequence_gap:") }) return null
        // Forward uint32 progression accepts rollover and gaps but never relabels a duplicate as fresh.
        fun advances(next: Long, previous: Long?) = previous == null ||
            ((next - previous) and 0xffffffffL) in 1L..0x7fffffffL
        if (!advances(frame.sequence, previousSequence) || !advances(frame.deviceMs, previousDeviceMs)) return null
        previousSequence = frame.sequence; previousDeviceMs = frame.deviceMs
        return H3RangeSample(currentBoot, frame.sequence,
            frame.distanceMm.indices.map { zone -> DemoTofCell(zone, frame.distanceMm[zone].toDouble(),
                frame.targetStatus[zone], frame.targetCount[zone], "KNOWN") },
            record.hostReceivedMonotonicNs / 1_000_000L)
    }
}

internal data class H3RangeSample(val boot: String, val sequence: Long,
    val cells: List<DemoTofCell>, val receivedMs: Long)

/** Silent reference on the fusion page. Share the source, not the model or the IMU gate. */
class H3Reference {
    data class Reading(val sequence: Long, val receivedMs: Long, val decision: DemoTofDecision,
        val axisProbe: DemoTofDecision)

    companion object {
        // The older mount used raw rows for left/right; the upright October mount used columns.
        // Keep this diagnostic separate: TofCorridorDemo already reverses both axes.
        fun axisProbe(cells: List<DemoTofCell>): DemoTofDecision = TofCorridorDemo.evaluate(
            8, 8, cells.map { it.copy(zone = it.zone % 8 * 8 + it.zone / 8) }, true)
    }

    private var adapter = H3RangeAdapter()
    @Volatile private var latest: Reading? = null

    @Synchronized fun accept(record: CnhCaptureRecord, nowNs: Long) {
        if (record.kind == "transport_connection" || record.kind == "boot") latest = null
        val sample = adapter.accept(record, nowNs) ?: return
        latest = Reading(sample.sequence, sample.receivedMs,
            TofCorridorDemo.evaluate(8, 8, sample.cells, true), axisProbe(sample.cells))
    }

    @Synchronized fun disconnect() {
        adapter = H3RangeAdapter()
        latest = null
    }

    fun at(nowMs: Long) = latest?.takeIf { HardwareWifiFreshness.fresh(it.receivedMs, 0, nowMs) }
}
