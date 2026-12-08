#!/usr/bin/env python3
"""Receiver-side WebRTC statistics, aligned with the clips cut by rtc_tool.py split.

Reads the chrome://webrtc-internals dump ("RTCStatsDump" format, also .gz), rebuilds the statistics
of the RECEIVED video (and audio) at every instant and assigns them:
  - to each recording, using the start time written in the times file (orari.txt);
  - to each clip, using its position in the recording (split_report.csv).

Usage:
  python webrtc_stats.py --dump rtcstats_dump.gz --times orari.txt \
      --session deepspeak-meet.mkv=C:/rtc/deepspeak/received/meet \
      --session fakeavceleb-zoom.mkv=C:/rtc/fakeavceleb/received/zoom ... \
      --out C:/rtc/webrtc

Writes in --out:
  timeseries_<platform>.csv      time series (1 row per sample) of the received video stream
  per_clip.csv                   statistics aggregated per clip (fps, resolution, bitrate,
                                 packet loss, freezes, codec), per session
  per_session.csv                summary per recording

Times file: one line per recording, "name.mkv | start dd/mm/yyyy hh:mm:ss | end dd/mm/yyyy hh:mm:ss".
"""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PLATFORM_OF_URL = (("meet.google.com", "meet"), ("zoom.us", "zoom"), ("teams.", "teams"))
VIDEO_FIELDS = ["frameWidth", "frameHeight", "framesPerSecond", "framesDecoded", "framesDropped",
                "freezeCount", "totalFreezesDuration", "pauseCount", "totalPausesDuration",
                "packetsLost", "packetsReceived", "bytesReceived", "jitter", "nackCount", "pliCount",
                "keyFramesDecoded", "codecId", "decoderImplementation"]
AUDIO_FIELDS = ["packetsLost", "packetsReceived", "bytesReceived", "jitter", "concealedSamples",
                "totalSamplesReceived", "concealmentEvents", "codecId"]


def open_dump(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8", errors="replace")


def platform_of(url):
    for key, name in PLATFORM_OF_URL:
        if key in (url or ""):
            return name
    return "other"


def read_dump(path):
    """Return {platform: [samples]} for the inbound-rtp video and audio streams."""
    pc_platform = {}
    state = defaultdict(dict)          # pc -> id -> stats object (updated by merging)
    samples = defaultdict(list)
    with open_dump(path) as f:
        for line in f:
            line = line.strip()
            if not line.startswith("["):
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            method, pc = entry[0], entry[1]
            if method == "create" and pc:
                pc_platform[pc] = platform_of(entry[3] if len(entry) > 3 else "")
            if method != "getStats" or not isinstance(entry[2], dict):
                continue
            objs = state[pc]
            for oid, obj in entry[2].items():
                if isinstance(obj, dict):
                    objs.setdefault(oid, {}).update(obj)
            codecs = {oid: o.get("mimeType", "") for oid, o in objs.items() if o.get("type") == "codec"}
            for oid in entry[2]:
                o = objs.get(oid, {})
                if o.get("type") != "inbound-rtp" or o.get("kind") not in ("video", "audio") or "timestamp" not in o:
                    continue
                fields = VIDEO_FIELDS if o["kind"] == "video" else AUDIO_FIELDS
                rec = {"platform": pc_platform.get(pc, "other"), "pc": pc, "kind": o["kind"],
                       "ssrc": o.get("ssrc"), "t_ms": float(o["timestamp"])}
                rec.update({k: o.get(k) for k in fields})
                rec["codec"] = codecs.get(o.get("codecId"), "")
                samples[rec["platform"]].append(rec)
    for recs in samples.values():
        recs.sort(key=lambda r: r["t_ms"])
    return samples


def main_stream(samples, kind):
    """The main received stream: for each sample, the stream with the most bytes received over time."""
    by_stream = defaultdict(list)
    for r in samples:
        if r["kind"] == kind:
            by_stream[(r["pc"], r["ssrc"])].append(r)
    out = []
    for recs in by_stream.values():
        prev = None
        for r in recs:
            r = dict(r)
            if prev is not None and r["bytesReceived"] is not None and prev["bytesReceived"] is not None:
                dt = (r["t_ms"] - prev["t_ms"]) / 1000
                r["kbps"] = (r["bytesReceived"] - prev["bytesReceived"]) * 8 / 1000 / dt if dt > 0 else None
            else:
                r["kbps"] = None
            out.append(r)
            prev = r
    # for every second keep the stream with the highest bitrate (the pinned sender)
    best = {}
    for r in out:
        sec = int(r["t_ms"] // 1000)
        if r["kbps"] is not None and (sec not in best or r["kbps"] > best[sec]["kbps"]):
            best[sec] = r
    return [best[s] for s in sorted(best)]


def read_orari(path):
    starts = {}
    for line in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[0].endswith(".mkv"):
            for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"):
                try:
                    starts[parts[0]] = (datetime.strptime(parts[1], fmt), datetime.strptime(parts[2], fmt))
                    break
                except ValueError:
                    pass
    return starts


def aggregate(rows):
    """Statistics of an interval: means, minima and counter increments."""
    rows = [r for r in rows if r.get("frameHeight") is not None or r.get("kbps") is not None]
    if not rows:
        return {}

    def vals(k):
        return [r[k] for r in rows if r.get(k) is not None]

    def delta(k):
        v = vals(k)
        return (v[-1] - v[0]) if len(v) >= 2 else None

    def mean(v):
        return sum(v) / len(v) if v else None

    lost, recv = delta("packetsLost"), delta("packetsReceived")
    h = vals("frameHeight")
    return {
        "n_samples": len(rows),
        "height_mean": mean(h), "height_min": min(h) if h else None,
        "width_mean": mean(vals("frameWidth")),
        "fps_mean": mean(vals("framesPerSecond")),
        "fps_min": min(vals("framesPerSecond")) if vals("framesPerSecond") else None,
        "kbps_mean": mean(vals("kbps")), "kbps_min": min(vals("kbps")) if vals("kbps") else None,
        "loss_pct": 100 * lost / (lost + recv) if lost is not None and recv and (lost + recv) > 0 else None,
        "freezes": delta("freezeCount"), "freeze_s": delta("totalFreezesDuration"),
        "frames_dropped": delta("framesDropped"),
        "jitter_ms_mean": 1000 * mean(vals("jitter")) if vals("jitter") else None,
        "res_changes": sum(1 for a, b in zip(h, h[1:]) if a != b),
        "codec": max(set(vals("codec")), key=vals("codec").count) if vals("codec") else "",
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--times", "--orari", dest="orari", required=True,
                    help="text file with the start and end time of each recording")
    ap.add_argument("--session", action="append", default=[], metavar="FILE.mkv=SPLIT_FOLDER",
                    help="recording and folder with split_report.csv (the name contains the platform)")
    ap.add_argument("--offset-s", type=float, default=0.0,
                    help="correction (s) to add to the start time of the recordings")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    samples = read_dump(args.dump)
    video = {p: main_stream(s, "video") for p, s in samples.items()}
    for p, rows in video.items():
        for r in rows:
            r["time"] = datetime.fromtimestamp(r["t_ms"] / 1000).isoformat(timespec="milliseconds")
        write_csv(out / f"timeseries_{p}.csv", rows)
        if rows:
            print(f"{p}: {len(rows)} seconds of video statistics, from {rows[0]['time'][11:19]} to {rows[-1]['time'][11:19]}")

    orari = read_orari(args.orari)
    per_clip, per_session = [], []
    for item in args.session:
        mkv, folder = item.split("=", 1)
        platform = next((name for key, name in PLATFORM_OF_URL if name in mkv), "other")
        if mkv not in orari:
            print(f"  {mkv}: not found in the times file, skipped")
            continue
        start, end = orari[mkv]
        t0 = start.timestamp() * 1000 + args.offset_s * 1000
        rows = video.get(platform, [])
        sess_rows = [r for r in rows if start.timestamp() * 1000 <= r["t_ms"] <= end.timestamp() * 1000]
        agg = aggregate(sess_rows)
        per_session.append({"recording": mkv, "platform": platform, "start": start.isoformat(),
                            "end": end.isoformat(), **agg})
        report = Path(folder) / "split_report.csv"
        if not report.exists():
            print(f"  {mkv}: missing {report}")
            continue
        with open(report, newline="", encoding="utf-8") as f:
            for c in csv.DictReader(f):
                if not c["rec_start_s"]:      # clip lost in the split (separator missing)
                    continue
                a = t0 + float(c["rec_start_s"]) * 1000
                b = t0 + float(c["rec_end_s"]) * 1000
                clip_rows = [r for r in rows if a <= r["t_ms"] <= b]
                per_clip.append({"recording": mkv, "platform": platform, "clip_id": c["clip_id"],
                                 "attack": c["attack"], "poi": c["poi"], **aggregate(clip_rows)})
        print(f"  {mkv}: {agg.get('n_samples', 0)} samples in the recording")

    write_csv(out / "per_session.csv", per_session)
    write_csv(out / "per_clip.csv", per_clip)
    print(f"wrote {out / 'per_session.csv'} and {out / 'per_clip.csv'}")


if __name__ == "__main__":
    main()
