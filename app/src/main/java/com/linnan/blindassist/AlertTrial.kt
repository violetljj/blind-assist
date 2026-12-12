package com.linnan.blindassist

import com.linnan.blindassist.device.glasses.H3Reference
import com.linnan.blindassist.feedback.HardwareDemoFeedbackPolicy
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/** Only the recorder sees the scene and markers. Neither detector has access to them. */
internal enum class TrialScene(val label: String, val approach: Boolean) {
    BAR("悬空横杆", true), DOOR("正对玻璃门", true),
    SIDE("路过橱窗", false), EMPTY("空走廊", false)
}

/** One foreground session. All times are offsets from elapsedRealtime(), never board time.
 * Keep only bounded numeric / categorical data, not a view, bitmap, network address or audio.
 */
internal class AlertTrial(
    val scene: TrialScene,
    val originMs: Long,
    private val uniDepth: Boolean,
    private val demoRules: Boolean,
) {
    val reference = H3Reference()
    private val policy = HardwareDemoFeedbackPolicy()
    private val axisPolicy = HardwareDemoFeedbackPolicy()
    private val ticks = ArrayList<JSONObject>()
    private val callbacks = ArrayList<JSONObject>()
    private var start: Long? = null
    private var line: Long? = null
    private var closed = false
    private var h3Count = 0
    private var fusionCount = 0
    private var firstH3: Long? = null
    private var firstFusion: Long? = null
    private var firstHead: Long? = null
    private var paired = 0
    private var observed = 0

    val full get() = ticks.size >= 3000
    fun mark(nowMs: Long): Boolean {
        if (closed || full || nowMs < originMs) return false
        val time = nowMs - originMs
        if (start == null) start = time
        else if (scene.approach && line == null && time > requireNotNull(start)) line = time
        else return false
        return true
    }

    /** Call on the same tick as the real announcer, with its strict (not displayed) verdict. */
    fun tick(nowMs: Long, view: MobileFusionView, strict: Boolean, speech: Boolean, request: FusionRequest?) {
        check(!closed && !full)
        val t = nowMs - originMs
        val sample = reference.at(nowMs)
        val d = sample?.decision
        val event = policy.update(nowMs, true, sample != null, d?.alert == true, d?.nearestMm)
        val h3Due = d?.alert == true && event != null
        val axis = sample?.axisProbe
        val axisEvent = axisPolicy.update(nowMs, true, sample != null, axis?.alert == true, axis?.nearestMm)
        val measured = start != null
        if (measured) {
            observed++
            if (strict && d != null && d.validZones > 0) paired++
            if (h3Due) { h3Count++; if (firstH3 == null) firstH3 = t }
            if (request != null) { fusionCount++; if (firstFusion == null) firstFusion = t }
            if (request != null && view.head && firstHead == null) firstHead = t
        }
        val row = JSONObject().put("ms", t).put("measured", measured)
            .put("h3_due", h3Due).put("h3_event", event?.name)
            .put("h3_seq", sample?.sequence).put("h3_ms", sample?.receivedMs?.minus(originMs))
            .put("h3_state", d?.state).put("h3_valid_zones", d?.validZones)
            .put("axis_state", axis?.state).put("axis_due", axis?.alert == true && axisEvent != null)
            .put("fusion_ready", strict).put("speech", speech).put("skipped", view.skipped)
            .put("pitch_deg", view.pitchDeg.takeIf { it.isFinite() })
            .put("roll_deg", view.rollDeg.takeIf { it.isFinite() })
            .put("limit_m", view.limitM.takeIf { it.isFinite() })
            .put("epoch", view.inputEpoch)
            .put("fusion_due", request != null).put("id", request?.id).put("tts", request?.state)
        if (strict) {
            row.put("fusion_seq", view.sequence).put("fusion_ms", view.receiptNs / 1_000_000 - originMs)
                .put("head", view.head).put("body", view.body).put("anchor", view.anchor)
                .put("walking", view.walking).put("height_m", view.heightM)
                .put("tof_head", view.tofHead).put("tof_body", view.tofBody)
                .put("rgb_head", view.rgbHead).put("rgb_body", view.rgbBody)
        }
        ticks.add(row)
    }

    @Synchronized fun progress(id: String, phase: String, nowMs: Long) {
        if (!closed && nowMs >= originMs) callbacks.add(JSONObject()
            .put("id", id).put("phase", phase).put("ms", nowMs - originMs))
    }

    @Synchronized fun finish(nowMs: Long, reason: String): TrialResult {
        check(!closed)
        closed = true
        val ids = ticks.mapNotNull { if (it.has("id")) it.getString("id") else null }.toSet()
        val selected = callbacks.filter { it.getString("id") in ids }
        val trace = JSONObject().put("schema", "alert-trial-v1").put("scene", scene.name)
            .put("trial_id", UUID.randomUUID().toString())
            .put("depth", if (uniDepth) "unidepth_s" else "dav2_s").put("demo_rules", demoRules)
            .put("start_ms", start).put("line_ms", line).put("end_ms", nowMs - originMs)
            .put("reason", reason).put("ticks", JSONArray(ticks))
            .put("callbacks", JSONArray(selected))
        fun timing(first: Long?): String {
            val at = line ?: return ""
            return when {
                first == null -> ""
                first <= at -> "（线前 ${at - first} ms）"
                else -> "（线后 ${first - at} ms）"
            }
        }
        val measuredIds = ticks.filter { it.getBoolean("measured") && it.has("id") }.map { it.getString("id") }.toSet()
        val starts = selected.filter { it.getString("phase") == "start" && it.getString("id") in measuredIds }
        val headNote = when {
            scene != TrialScene.BAR -> ""
            firstHead == null -> "未见头部提醒请求。"
            else -> "首次头部请求${timing(firstHead).ifEmpty { "距起点 ${requireNotNull(firstHead) - requireNotNull(start)} ms" }}。"
        }
        val message = if (observed == 0) "未记录到起点后的数据，不能比较。"
        else "提醒请求：基础 $h3Count 次${timing(firstH3)}，融合 $fusionCount 次${timing(firstFusion)}。" +
            headNote +
            "语音引擎开始 ${starts.size} 次${timing(starts.firstOrNull()?.getLong("ms"))}，不代表听到了声音。" +
            "两路都有数据 $paired/$observed 次检查。"
        return TrialResult(trace, message)
    }
}

internal class TrialResult(val trace: JSONObject, val summary: String) {
    /** Atomic publication: an interrupted write isn't a completed trial. */
    fun save(root: File): File {
        val dir = File(root, "alert-trials")
        check(dir.isDirectory || dir.mkdirs()) { "无法创建记录目录" }
        val stem = "trial-${System.currentTimeMillis()}-${trace.getString("trial_id")}"
        val part = File(dir, "$stem.part")
        check(part.createNewFile())
        part.outputStream().use { it.write(trace.toString().toByteArray()); it.fd.sync() }
        return File(dir, "$stem.json").also { check(part.renameTo(it)) { "记录未写完，已保留临时文件" } }
    }
}
