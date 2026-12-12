import unittest
from score_alert_trial import score


def trial(scene="BAR"):
    data = dict(schema="alert-trial-v1", trial_id="test", scene=scene, depth="dav2_s", demo_rules=True,
                start_ms=100, end_ms=600, reason="stop", ticks=[], callbacks=[])
    if scene in ("BAR", "DOOR"):
        data["line_ms"] = 400
    for ms in range(0, 600, 100):
        data["ticks"].append(dict(ms=ms, measured=ms >= 100, h3_due=False, axis_due=False,
                                  fusion_ready=True, head=False, body=False,
                                  fusion_due=False, h3_valid_zones=1, h3_state="UNKNOWN", anchor="TOF",
                                  speech=True))
    return data


class ScoreTest(unittest.TestCase):
    def test_callback_does_not_establish_sound(self):
        data = trial()
        data["ticks"][2].update(fusion_due=True, head=True, body=False, tts="queued", id="f1", fusion_ms=120)
        data["callbacks"] = [dict(id="f1", phase="start", ms=300)]
        result = score(data)
        self.assertEqual(result["语音引擎"]["请求到开始回调_ms"], [100])
        self.assertEqual(result["现场声音"], "未核对")
        self.assertEqual(result["融合请求"]["首次距参考线_ms"], 200)
        audio = dict(trial_id="test", reviewed_full_interval=True, source="synthetic",
                     uncertainty_ms=30, onsets=[dict(id="f1", ms=480)])
        self.assertEqual(score(data, audio)["现场声音"]["观察"], "到线后")
        self.assertEqual(score(data, audio)["现场声音"]["对应测距收包到出声_ms"]["f1"], 360)
        audio["uncertainty_ms"] = 90
        self.assertEqual(score(data, audio)["现场声音"]["观察"], "与到线同时或无法区分")
        audio["trial_id"] = "other"
        with self.assertRaises(ValueError):
            score(data, audio)

    def test_unavailable_is_not_silence_or_a_miss(self):
        data = trial("EMPTY")
        data["ticks"][1]["fusion_ready"] = False
        data["ticks"][2]["h3_valid_zones"] = 0
        result = score(data)
        self.assertEqual(result["双路有数据次数"], 3)
        self.assertEqual(result["基础测距请求"]["观察"], "无法判断是否安静")
        self.assertEqual(result["融合请求"]["观察"], "无法判断是否安静")
        data = trial("DOOR")
        data["reason"] = "background"
        self.assertEqual(score(data)["融合请求"]["观察"], "无法判断是否漏报")
        data["reason"] = "stop"
        data["end_ms"] = 2000
        self.assertEqual(score(data)["基础测距请求"]["观察"], "无法判断是否漏报")

    def test_prewarm_reminder_and_invalid_order(self):
        data = trial("SIDE")
        for i in (0, 2, 4):
            data["ticks"][i].update(h3_due=True, h3_state="ALERT_SUPPORTED", h3_ms=i * 100)
        result = score(data)
        self.assertTrue(result["起点前已发请求"])
        self.assertEqual(result["基础测距请求"]["次数"], 2)
        self.assertEqual(result["基础测距请求"]["估算报警状态时长_ms"], 200)
        self.assertEqual(result["基础测距请求"]["观察"], "有打扰")
        data["ticks"][3]["ms"] = 1
        with self.assertRaises(ValueError):
            score(data)

    def test_no_mark_cannot_be_scored(self):
        data = trial("EMPTY")
        del data["start_ms"]
        for row in data["ticks"]:
            row["measured"] = False
        self.assertIn("无法评价", score(data)["状态"])


if __name__ == "__main__":
    unittest.main()
