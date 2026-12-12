package com.linnan.blindassist

import com.linnan.blindassist.capture.CnhCaptureDecoder
import com.linnan.blindassist.capture.CnhCaptureRecord
import com.linnan.blindassist.capture.ImuCaptureDecoder
import com.linnan.blindassist.capture.ImuCaptureRecord
import com.linnan.blindassist.feedback.HardwareDemoFeedbackPolicy
import com.linnan.blindassist.device.glasses.H3Reference
import com.linnan.blindassist.risk.DemoTofCell
import com.linnan.blindassist.risk.TofCorridorDemo
import com.linnan.blindassist.vision.AtomRgbGeometry
import com.linnan.blindassist.vision.AtomRgbTwoOfThree
import com.linnan.blindassist.vision.CnhStrongEngine
import com.linnan.blindassist.vision.MobileFusionCamera
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import kotlin.math.abs
import org.json.JSONObject
import org.junit.Assume.assumeNotNull
import org.junit.Test

/**
 * Development replay, not an Android timing test or obstacle labels. Evaluate at each ToF receipt,
 * ignoring inference/display delay. Cached RGB scores come from FusionReplayDeviceTest (h=1.35 m),
 * which processes images even during CNH warmup. No glass-specific model runs here.
 * -PthreeSceneReplay=true selects the nine historical clips; a new batch name instead reads
 * artifacts.local/work/<batch>/{raw/capture-*,replay/capture-*_h135.jsonl}.
 */
class ThreeSceneReplayTest {
    private class PathState {
        val votes = AtomRgbTwoOfThree()
        val reminders = FusionReminderPolicy()
    }

    @Test fun compareAtReceiptTime() {
        val requested = System.getProperty("threeSceneReplay")
        assumeNotNull(requested)
        val batch = requireNotNull(requested)
        val work = File(requireNotNull(System.getProperty("replayWork")))
        val out = Files.createTempDirectory(work.toPath(), "three-scene-replay-").toFile()
        println("Replay output: $out")
        val models = File(work, "mobile-fusion-integration-20261012")
        val camera = MobileFusionCamera(models)
        val calibration = camera.calibration
        val geometry = AtomRgbGeometry(480, 640, calibration.copy(
            cameraFromTof = MobileFusionDemoRules.withoutPitch(calibration.cameraFromTof)))
        val model = File(models, "cnh_strong_m3.onnx")
        val coeff = File(models, "cnh_strong_calibration.bin")
        val receipt = JSONObject(File(models, "cnh_strong_export_receipt.json").readText())
        fun hash(f: File) = MessageDigest.getInstance("SHA-256").digest(f.readBytes()).joinToString("") { "%02x".format(it) }
        check(hash(model) == receipt.getString("modelSha256") && hash(coeff) == receipt.getString("calibrationBinarySha256"))

        CnhStrongEngine(model, coeff).use { engine ->
            val historical = batch == "true"
            if (historical) {
                for (id in listOf("04-empty_corridor", "4b-empty_corridor_dark", "08-head_crossbar", "09-empty_corridor_reboot")) {
                    val source = File(work, "real-labeled-capture-20261011/$id/attempt-01/frames.jsonl")
                    val decoder = CnhCaptureDecoder()
                    val tof = source.readLines().map { line ->
                        val row = JSONObject(line)
                        decoder.feed((row.getJSONObject("sensor").toString() + "\n").toByteArray(),
                            row.getLong("host_received_monotonic_ns")).single()
                    }
                    replay(id, tof, emptyList(), null, engine, camera, geometry, out)
                    // Sensitivity only. These records contain no IMU. Do not fit pose to labels.
                    for (pitch in listOf(-10, -25)) {
                        val alt = File(out, "pitch_$pitch").apply { mkdirs() }
                        replay(id, tof, emptyList(), null, engine, camera, geometry, alt, pitch.toDouble())
                    }
                }
            }
            require(batch.matches(Regex("[a-zA-Z0-9][a-zA-Z0-9_.-]*")))
            val root = File(work, if (historical) "unidepth-atom-app-20261118" else batch)
            val sources = if (historical) listOf("", "b").map { File(work, "frozen-eval-capture-20261013$it/raw") }
                else listOf(File(root, "raw"))
            val caches = File(root, "replay").listFiles()!!.filter {
                it.name.startsWith("capture-") && it.name.endsWith("_h135.jsonl")
            }.sorted()
            check(caches.isNotEmpty() && (!historical || caches.size == 5))
            if (!historical) {
                val captures = sources.single().listFiles()!!.filter { it.isDirectory && it.name.startsWith("capture-") }
                check(captures.map { it.name }.toSet() == caches.map { it.name.removeSuffix("_h135.jsonl") }.toSet())
            }
            for (cache in caches) {
                val id = cache.name.removeSuffix("_h135.jsonl")
                val raw = sources.map { File(it, id) }.single { it.isDirectory }
                val tofDecoder = CnhCaptureDecoder()
                val imuDecoder = ImuCaptureDecoder()
                val tof = decode(raw, "tof") { bytes, ns -> tofDecoder.feed(bytes, ns).single().takeIf { it.frame != null } }
                val imu = decode(raw, "imu") { bytes, ns -> imuDecoder.feed(bytes, ns).single().takeIf { it.frame != null } }
                replay(id, tof, imu, cache.readLines().map { JSONObject(it) }, engine, camera, geometry, out)
            }
        }
    }

    // Respect byte offsets and partial trailing packets. Never turn an incomplete line into a frame.
    private fun <T : Any> decode(root: File, name: String, parse: (ByteArray, Long) -> T?): List<T> {
        val bytes = File(root, "$name.raw.jsonl").readBytes()
        var offset = 0
        return File(root, "$name.index.jsonl").readLines().mapNotNull { line ->
            val index = JSONObject(line)
            check(index.getInt("raw_byte_offset") == offset)
            val start = offset
            offset += index.getInt("raw_byte_length")
            check(offset in (start + 1)..bytes.size)
            val sample = if (bytes[offset - 1] == 10.toByte())
                parse(bytes.copyOfRange(start, offset), index.getLong("received_elapsed_ns"))
            else null.also { check(offset == bytes.size) }
            check((sample != null) == index.getBoolean("valid_frame")) { "$name index mismatch at $start" }
            sample
        }.also { check(offset == bytes.size) }
    }

    private fun replay(
        id: String, frames: List<CnhCaptureRecord>, imu: List<ImuCaptureRecord>, cache: List<JSONObject>?,
        engine: CnhStrongEngine, camera: MobileFusionCamera, geometry: AtomRgbGeometry, out: File,
        assumedPitch: Double = 0.0,
    ) {
        require(frames.isNotEmpty() && (cache == null || cache.size == frames.size))
        check(imu.zipWithNext().all { (a, b) -> a.hostReceivedMonotonicNs <= b.hostReceivedMonotonicNs })
        engine.reset()
        val baselines = listOf("basic", "axis_probe").associateWith { HardwareDemoFeedbackPolicy() }
        val gait = MobileGaitDetector()
        val inputs = MobileFusionInputBuffer()
        val paths = (if (cache == null) listOf("strong") else listOf("strong", "dav2", "ud")).associateWith { PathState() }
        val start = frames.first().hostReceivedMonotonicNs / 1_000_000
        var previous = start
        var nextImu = 0
        val results = frames.mapIndexed { i, record ->
            val frame = checkNotNull(record.frame)
            check(record.issues.all { it.startsWith("sequence_gap:") }) { "$id ${record.issues}" }
            val ns = record.hostReceivedMonotonicNs
            val ms = ns / 1_000_000
            check(ms >= previous)
            val gap = ms - previous > 750
            if (gap) {
                baselines.values.forEach { it.update(previous + 751, true, false, false, null) }
                paths.values.forEach { it.reminders.due(previous + 751, false, false) }
            }
            previous = ms
            val cells = List(64) { z -> DemoTofCell(z, frame.distanceMm[z].toDouble(), frame.targetStatus[z],
                frame.targetCount[z], "KNOWN") }
            val row = JSONObject().put("ms", ms - start).put("seq", frame.sequence).put("gap750", gap)
            baselines.forEach { (key, policy) ->
                val range = if (key == "basic") TofCorridorDemo.evaluate(8, 8, cells, true)
                    else H3Reference.axisProbe(cells)
                val event = policy.update(ms, true, true, range.alert, range.nearestMm)
                row.put("valid_zones", range.validZones).put("${key}_state", range.state)
                    .put("${key}_event", event?.name ?: JSONObject.NULL).put("${key}_request", range.alert && event != null)
                    .put("${key}_alert", range.alert)
            }

            while (nextImu < imu.size && imu[nextImu].hostReceivedMonotonicNs <= ns) {
                val sample = imu[nextImu++]
                inputs.addImu(sample)
                gait.add(sample.hostReceivedMonotonicNs, checkNotNull(sample.frame).accelG)
            }
            val depth = cache?.get(i)
            val pose = if (depth == null) assumedPitch to 0.0 else inputs.match(ns).imu?.frame?.let(camera::attitude)
            if (depth != null) {
                check(depth.getLong("tof_seq") == frame.sequence && depth.getLong("tof_receipt_ns") == ns)
                check(depth.getBoolean("pose_ok") == (pose != null))
            }
            val walking = gait.walking(ns)
            val limit = MobileFusionDemoRules.limitM(walking)
            val strong = pose?.let { (pitch, roll) ->
                val hist = FloatArray(1024) { k ->
                    Math.scalb(frame.histRaw[k/16][k%16].toDouble(), -frame.histScaler[k/16][k%16]).toFloat()
                }
                val ambient = FloatArray(64) { k -> Math.scalb(frame.ambientRaw[k].toDouble(), -frame.ambientScaler[k]).toFloat() }
                engine.process(hist, ambient, frame.sequence, frame.deviceMs, pitch, roll)
            }
            if (pose == null) engine.reset()
            val reason = when {
                pose == null -> "NO_IMU"
                strong?.ready != true -> "WARMUP"
                !AtomRgbGeometry.poseInEnvelope(pose.first, pose.second) -> "POSE_REJECT"
                else -> "READY"
            }
            val ready = reason == "READY"
            val rgb = depth != null && pose != null && !depth.isNull("rgb")
            if (rgb) {
                check(abs(depth.getDouble("pitch_deg") - pose.first) < 1e-6)
                check(abs(depth.getDouble("roll_deg") - pose.second) < 1e-6)
            }
            val distance = pose?.let { geometry.tofQueryDepth(frame.distanceMm.map(Int::toDouble).toDoubleArray(),
                frame.targetStatus.toIntArray(), it.first, it.second) }
            val th = ready && MobileFusionDemoRules.keepTof(strong!!.headStrong, distance!!.first, limit)
            val tb = ready && MobileFusionDemoRules.keepTof(strong!!.bodyStrong, distance!!.second, limit)
            row.put("status", reason).put("rgb", rgb).put("walking", walking).put("limit_m", limit)
                .put("strong_head_raw", strong?.headStrong == true).put("strong_body_raw", strong?.bodyStrong == true)
                .put("tof_head", th).put("tof_body", tb)
            paths.forEach { (key, state) ->
                fun rgbAlert(zone: String): Boolean {
                    if (!ready || key == "strong" || !rgb) return false
                    val name = "${key}_$zone"
                    return MobileFusionDemoRules.keepRgb(depth.getBoolean(name), depth.optDouble("${name}_m"), limit)
                }
                if (!ready || strong?.historyReset == true) state.votes.reset()
                val (head, body) = if (ready) state.votes.push(th || rgbAlert("head"), tb || rgbAlert("body"))
                    else false to false
                row.put("${key}_head", head).put("${key}_body", body)
                    .put("${key}_request", state.reminders.due(ms, head, body))
            }
            row
        }
        File(out, "$id.jsonl").bufferedWriter().use { writer -> results.forEach { writer.appendLine(it.toString()) } }
        fun count(key: String) = results.count { it.getBoolean(key) }
        val summary = JSONObject().put("capture", id)
            .put("pose", if (cache == null) "ASSUMED_${assumedPitch.toInt()}_0_STILL" else "IMU")
            .put("frames", results.size).put("duration_ms", previous - start).put("gaps750", count("gap750"))
            .put("missing_seq", results.zipWithNext().sumOf { (a,b) -> b.getLong("seq") - a.getLong("seq") - 1 })
            .put("zero_valid_zones", results.count { it.getInt("valid_zones") == 0 })
            .put("basic_unknown", results.count { it.getString("basic_state") == "UNKNOWN" })
            .put("status", results.groupingBy { it.getString("status") }.eachCount())
            .put("walking", count("walking")).put("rgb", if (cache == null) JSONObject.NULL else count("rgb"))
            .put("ready_with_rgb", if (cache == null) JSONObject.NULL else results.count {
                it.getBoolean("rgb") && it.getString("status") == "READY"
            })
        for (key in baselines.keys + paths.keys) {
            val requests = results.filter { it.getBoolean("${key}_request") }
            val stats = JSONObject().put("requests", requests.size).put("first_ms", requests.firstOrNull()?.getLong("ms") ?: JSONObject.NULL)
            if (key in baselines) stats.put("alert_frames", count("${key}_alert"))
            else stats.put("head_frames", count("${key}_head")).put("body_frames", count("${key}_body"))
            summary.put(key, stats)
        }
        File(out, "summary.jsonl").appendText("$summary\n")
        println(summary)
    }
}
