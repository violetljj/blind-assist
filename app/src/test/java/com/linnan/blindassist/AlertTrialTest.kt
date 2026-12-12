package com.linnan.blindassist

import com.linnan.blindassist.capture.CnhCaptureFrame
import com.linnan.blindassist.capture.CnhCaptureRecord
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class AlertTrialTest {
    private val origin = 10_000L
    private fun trial(scene: TrialScene = TrialScene.BAR) = AlertTrial(scene, origin, false, true)
    private fun sample(t: Long, seq: Long, valid: Boolean = true) = CnhCaptureRecord(2,
        byteArrayOf(), t * 1_000_000, "cnh_frame", CnhCaptureFrame(seq, seq * 200, 10, 1,
            List(64) { 1000 }, List(64) { if (valid) 5 else 255 }, List(64) { 1 },
            emptyList(), emptyList(), emptyList(), emptyList(), emptyList()), emptyList())
    private fun boot() = CnhCaptureRecord(1, """{"boot_id":"a"}""".toByteArray(),
        0, "transport_connection", null, emptyList())

    @Test fun policyUsesTheRealRepeatAndQuietBoundaries() {
        val p = FusionReminderPolicy()
        assertTrue(p.due(100, true, false))
        assertFalse(p.due(1599, true, true))
        assertTrue(p.due(1600, true, true))
        assertFalse(p.due(7599, true, true))
        assertTrue(p.due(7600, true, true))
        assertFalse(p.due(7700, false, false))
        assertFalse(p.due(8699, false, false))
        assertFalse(p.due(8699, true, true))
        assertFalse(p.due(8700, false, false))
        assertFalse(p.due(9700, false, false))
        assertTrue(p.due(9800, true, true))
        p.reset()
        assertTrue(p.due(9900, true, true))
    }

    @Test fun sameStreamDoesNotNeedImuAndCannotStayFreshOnDuplicatesOrDisconnection() {
        val r = trial()
        val v = MobileFusionView()
        r.reference.accept(boot(), 0)
        r.mark(origin)
        r.reference.accept(sample(origin, 1), origin * 1_000_000)
        r.tick(origin, v, false, true, null)
        r.reference.accept(sample(origin + 500, 1), (origin + 500) * 1_000_000)
        assertNotNull(r.reference.at(origin + 750))
        r.tick(origin + 751, v, false, true, null)
        r.reference.disconnect()
        r.reference.accept(sample(origin + 800, 2), (origin + 800) * 1_000_000)
        assertNull(r.reference.at(origin + 800))
        r.reference.accept(boot(), 0)
        r.reference.accept(sample(origin + 900, 3), (origin + 900) * 1_000_000)
        r.tick(origin + 900, v, false, true, null)
        r.reference.disconnect()
        assertNull(r.reference.at(origin + 901))
        val ticks = r.finish(origin + 950, "stop").trace.getJSONArray("ticks")
        assertTrue(ticks.getJSONObject(0).getBoolean("h3_due"))
        assertFalse(ticks.getJSONObject(0).getBoolean("fusion_ready"))
        assertEquals("CONNECTION_LOST", ticks.getJSONObject(1).getString("h3_event"))
        assertFalse(ticks.getJSONObject(1).getBoolean("h3_due"))
        assertEquals("RECOVERED_OBSTACLE", ticks.getJSONObject(2).getString("h3_event"))
    }

    @Test fun requestsCallbacksAndMarksHaveSeparateTimesAndNoImageOrText() {
        val r = trial()
        val v = MobileFusionView(ready=true, head=true, sequence=8, receiptNs=(origin+130)*1_000_000,
            pitchDeg=-10.0, rollDeg=2.1, limitM=0.8)
        r.tick(origin, MobileFusionView(), false, true, null)
        assertTrue(r.mark(origin + 100))
        r.progress("unrelated", "start", origin + 190)
        r.tick(origin + 210, v, true, true, FusionRequest("fusion-1", "do not log me", "queued"))
        assertTrue(r.mark(origin + 260))
        assertFalse(r.mark(origin + 261))
        r.progress("fusion-1", "start", origin + 290)
        r.progress("fusion-1", "stop", origin + 300)
        val result = r.finish(origin + 400, "stop")
        r.progress("fusion-1", "done", origin + 401)
        assertFalse(r.mark(origin + 402))
        assertTrue(result.summary.contains("首次头部请求（线前 50 ms）"))
        assertTrue(result.summary.contains("线后 30 ms"))
        val raw = result.trace.toString()
        assertFalse(raw.contains("unrelated") || raw.contains("do not log me"))
        val log = JSONObject(raw)
        assertEquals(2, log.getJSONArray("callbacks").length())
        val ticks = log.getJSONArray("ticks")
        assertFalse(ticks.getJSONObject(0).getBoolean("measured"))
        assertEquals(130, ticks.getJSONObject(1).getInt("fusion_ms"))
        assertEquals(-10.0, ticks.getJSONObject(1).getDouble("pitch_deg"), 0.0)
        assertEquals("queued", ticks.getJSONObject(1).getString("tts"))
        // In the opt-in replay job, also exercise the phone writer and host reader on one fixture.
        System.getProperty("replayWork")?.let { work ->
            val saved = result.save(java.io.File(work, "alert-trial-synthetic"))
            assertEquals(log.getString("trial_id"), JSONObject(saved.readText()).getString("trial_id"))
            println("Synthetic trial: $saved")
        }
    }

    @Test fun bodyOnlyAndMutedMustNotCountAsHeadOrAudio() {
        val r = trial()
        r.mark(origin)
        val v = MobileFusionView(ready=true, body=true, sequence=1, receiptNs=origin*1_000_000)
        r.tick(origin + 10, v, true, false, FusionRequest("fusion-1", "body", "muted"))
        val result = r.finish(origin + 100, "stop")
        assertTrue(result.summary.contains("未见头部提醒请求"))
        assertTrue(result.summary.contains("语音引擎开始 0 次"))
        assertEquals("muted", result.trace.getJSONArray("ticks").getJSONObject(0).getString("tts"))
    }

    @Test fun noStartOrMissingInputsAreNotClearEvidence() {
        val r = trial(TrialScene.EMPTY)
        r.tick(origin, MobileFusionView(), false, false, null)
        val log = r.finish(origin + 10, "background")
        assertFalse(log.trace.has("start_ms"))
        assertTrue(log.summary.contains("不能比较"))
        val s = trial(TrialScene.SIDE)
        assertTrue(s.mark(origin))
        assertFalse(s.mark(origin + 1))
        s.reference.accept(boot(), 0)
        s.reference.accept(sample(origin, 1, false), origin * 1_000_000)
        s.tick(origin, MobileFusionView(), false, false, null)
        val row = s.finish(origin + 50, "stop").trace.getJSONArray("ticks").getJSONObject(0)
        assertEquals("UNKNOWN", row.getString("h3_state"))
        assertEquals(0, row.getInt("h3_valid_zones"))
        assertFalse(row.has("fusion_seq"))
    }
}
