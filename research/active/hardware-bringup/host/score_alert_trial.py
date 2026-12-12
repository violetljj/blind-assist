"""Score one opt-in Android alert-trial-v1 file. No inference, labels or thresholds on the phone."""
import argparse
import json
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def millis(value):
    require(type(value) is int and value >= 0, f"无效的毫秒数：{value!r}")
    return value


def score(log, audio=None):
    require(log["schema"] == "alert-trial-v1" and log["scene"] in ("BAR", "DOOR", "SIDE", "EMPTY"),
            "文件类型或场景不符")
    approach = log["scene"] in ("BAR", "DOOR")
    end = millis(log["end_ms"])
    start = log.get("start_ms")
    line = log.get("line_ms")
    if start is not None:
        require(millis(start) <= end, "起点在结束之后")
    if line is not None:
        require(approach and start is not None and start < millis(line) <= end, "参考线标记无效")
    prev = 0
    seen = set()
    ticks = []
    for tick in log["ticks"]:
        t = millis(tick["ms"])
        require(prev <= t <= end, "检查时间倒退或越界")
        prev = t
        for key in ("measured", "h3_due", "axis_due", "fusion_ready", "fusion_due", "speech"):
            require(type(tick[key]) is bool, f"{key} 不是布尔值")
        # Marks may fall on the same millisecond as a tick. Preserve their recorded order.
        if tick["measured"]:
            require(start is not None and t >= start, "检查早于起点")
        else:
            require(not ticks and (start is None or t <= start), "起点和检查顺序不符")
        if tick["h3_due"]:
            require(tick.get("h3_valid_zones", 0) > 0 and tick.get("h3_state", "").startswith("ALERT_"),
                    "基础提醒没有测距依据")
        if tick["fusion_due"]:
            require(tick["fusion_ready"] and (tick["head"] or tick["body"])
                    and tick["id"] not in seen and tick["tts"] in ("queued", "muted", "unavailable", "rejected"),
                    "融合提醒缺少依据或编号重复")
            require(0 <= t - millis(tick["fusion_ms"]) <= 750, "融合请求使用了过期或未来的数据")
            seen.add(tick["id"])
        if tick["measured"]:
            ticks.append(tick)

    result = {"场景": log["scene"], "模型": log["depth"], "演示规则": log["demo_rules"],
              "结束原因": log["reason"], "起点后检查次数": len(ticks)}
    if not ticks:
        result["状态"] = "无法评价：未标起点或起点后无数据"
        return result

    def h3_ok(t):
        return t.get("h3_valid_zones", 0) > 0

    def fusion_ok(t):
        return t["fusion_ready"]

    times = [start] + [t["ms"] for t in ticks] + [end]
    gap = max(b - a for a, b in zip(times, times[1:]))
    result.update({"时长_ms": end - start, "最长检查间隔_ms": gap,
                   "双路有数据次数": sum(h3_ok(t) and fusion_ok(t) for t in ticks),
                   "融合无图像尺度次数": sum(fusion_ok(t) and t["anchor"] == "NONE" for t in ticks),
                   "起点前已发请求": any(not t["measured"] and (t["h3_due"] or t["fusion_due"])
                                       for t in log["ticks"])})
    complete = log["reason"] == "stop" and gap <= 750

    def describe(events, available, uncertainty=0):
        first = min(events, default=None)
        lead = line - first if first is not None and line is not None else None
        if not approach:
            label = "有打扰" if events else "未触发" if available else "无法判断是否安静"
        elif line is None:
            label = "未标参考线"
        elif first is None:
            label = "本段未报" if available else "无法判断是否漏报"
        elif abs(lead) <= uncertainty:
            label = "与到线同时或无法区分"
        else:
            label = "到线前" if lead > 0 else "到线后"
        return {"次数": len(events), "首次距起点_ms": None if first is None else first - start,
                "首次距参考线_ms": lead, "观察": label}

    for name, due, valid in (("基础测距请求", "h3_due", h3_ok), ("仅交换测距行列", "axis_due", h3_ok),
                             ("融合请求", "fusion_due", fusion_ok)):
        count = sum(valid(t) for t in ticks)
        result[name] = describe([t["ms"] for t in ticks if t[due]], complete and count == len(ticks))
        result[name]["有数据次数"] = count
    # Hold a sampled state until the next check, but never extend it past input freshness.
    # The first tick can be later than the marker; do not fill that blind interval.
    for name, clock, active in (
        ("基础测距请求", "h3_ms", lambda t: t.get("h3_state", "").startswith("ALERT_")),
        ("仅交换测距行列", "h3_ms", lambda t: t.get("axis_state", "").startswith("ALERT_")),
        ("融合请求", "fusion_ms", lambda t: fusion_ok(t) and (t["head"] or t["body"])),
    ):
        spans = []
        for t, next_ms in zip(ticks, times[2:]):
            if active(t):
                receipt = millis(t[clock])
                require(0 <= t["ms"] - receipt <= 750, "报警的输入时间无效")
                spans.append(min(next_ms, receipt + 750) - t["ms"])
        result[name].update({"报警状态检查次数": len(spans), "估算报警状态时长_ms": sum(spans)})
    result["融合请求"]["其中提示头部"] = describe(
        [t["ms"] for t in ticks if t["fusion_due"] and t["head"]],
        complete and all(fusion_ok(t) for t in ticks))
    pitches = [t["pitch_deg"] for t in ticks if "pitch_deg" in t]
    result["俯仰范围_度"] = [min(pitches), max(pitches)] if pitches else None
    requests = {t["id"]: t for t in ticks if t["fusion_due"]}
    starts = {}
    for c in log["callbacks"]:
        require(c["id"] in seen and millis(c["ms"]) <= end, "语音回调缺少对应请求或越界")
        if c["phase"] == "start" and c["id"] in requests:
            request = requests[c["id"]]
            require(request["ms"] <= c["ms"] and c["id"] not in starts, "语音开始时间倒退或重复")
            starts[c["id"]] = c["ms"]
    result["语音引擎"] = {"开始回调次数": len(starts),
                        "请求到开始回调_ms": [ms - requests[k]["ms"] for k, ms in starts.items()],
                        "已入队未见开始回调": [k for k, t in requests.items() if t["tts"] == "queued" and k not in starts],
                        "未入队": {k: t["tts"] for k, t in requests.items() if t["tts"] != "queued"}}
    result["现场声音"] = "未核对"
    if audio is not None:
        # Independent review of the complete marked interval, mapped to the on-screen trial timer.
        require(audio["trial_id"] == log["trial_id"] and audio["reviewed_full_interval"] is True
                and audio["source"].strip(), "外部录音与本段不匹配或没有完整复核")
        error = millis(audio["uncertainty_ms"])
        onsets, delays = [], {}
        for event in audio["onsets"]:
            t = millis(event["ms"])
            require(start <= t <= end, "声音起点超出复核区间")
            onsets.append(t)
            key = event.get("id")
            if key is not None:
                require(key in requests and key not in delays and requests[key]["tts"] == "queued"
                        and t + error >= requests[key]["ms"], "声音与融合请求不匹配")
                delays[key] = t - requests[key]["ms"]
        result["现场声音"] = describe(onsets, complete and all(t["speech"] for t in ticks)
                                  and all(fusion_ok(t) for t in ticks), error)
        result["现场声音"].update({"对时误差_ms": error, "请求到出声_ms": delays,
                            "对应测距收包到出声_ms": {
                                k: requests[k]["ms"] - requests[k]["fusion_ms"] + d for k, d in delays.items()
                            }})
    return result


def main():
    parser = argparse.ArgumentParser(description="看每段的提醒请求和实声，正数表示在参考线前")
    parser.add_argument("trial", type=Path)
    parser.add_argument("--audio", type=Path, help="另机实录的人工复核 JSON，不是 TTS 回调")
    args = parser.parse_args()
    try:
        def load(path):
            return json.loads(path.read_text(encoding="utf-8-sig"))
        summary = score(load(args.trial), load(args.audio) if args.audio else None)
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        parser.error(f"无法核对：{exc}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
