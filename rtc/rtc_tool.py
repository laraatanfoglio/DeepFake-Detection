#!/usr/bin/env python3
"""Tools for the RTC dataset (RTCFake style): clip selection, playlist and splitting.

Three subcommands, to be used in this order:

  select   manifest.csv -> selection.csv
           Draws at random (fixed seed) N identities that have every attack type and, for each,
           n_real genuine videos + n_per_attack clips per attack. Random playback order.

  build    selection.csv -> clean/<clip_id>.mp4, playlist.mp4, timeline.csv
           clean/      : "clean" reference version of each clip (the original, or trimmed
                         to --max-dur seconds). This is the one to re-score with the 4 branches.
           playlist.mp4: warm-up + [separator + clip] x N + final separator,
                         at the resolution/fps of the OBS virtual camera.
           timeline.csv: expected start/end of each clip in the playlist.

  split    receiver's OBS recording + timeline.csv -> received/<clip_id>.mp4
           Finds the green separators, cuts each clip, crops the video tile
           (bounding box of the green) and checks the duration against the original.

Required manifest (CSV, one row per video) with at least the columns:
  dataset, poi, video_id, path, role, attack, label_video, label_audio
  - role   : "reference" or "test" (only "test" rows are selected)
  - attack : "real" for genuine videos; for fakes a string identifying the attack type
             (e.g. "faceswap", "lipsync", "fvfa", "rvfa"): each distinct value is a group.
  - optional column "valid": if present, only rows with valid = 1/true are kept
    (e.g. clips with a valid clean score in all 4 branches).

Requires: Python 3.10+, numpy, ffmpeg and ffprobe on the PATH.

Examples:
  python rtc_tool.py select --manifest manifest.csv --dataset FakeAVCeleb --n-poi 8 \
      --attacks faceswap lipsync fvfa rvfa --out work_fav/selection.csv
  python rtc_tool.py build --selection work_fav/selection.csv --manifest manifest.csv \
      --out work_fav --width 1280 --height 720
  python rtc_tool.py split --recording rec_meet.mkv --timeline work_fav/timeline.csv \
      --out work_fav/received/meet
"""

import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

SEP_COLOR = "0x00FF00"   # separator: pure green
SEP_TONE_HZ = 1000       # separator: 1 kHz tone
AUDIO_RATE = 48000
REQUIRED = ["dataset", "poi", "video_id", "path", "role", "attack", "label_video", "label_audio"]
THREADS = None  # set by --threads: limits CPU and memory of the ffmpeg encoders
PATH_MAP = []  # set by --path-map: [(old prefix, new prefix)]
PRESET = "veryfast"  # set by --preset: x264 speed (with CRF 10-12 quality stays very high)


# --------------------------------------------------------------------------- utilities

def die(msg):
    sys.exit(f"error: {msg}")


def run(cmd):
    """Run ffmpeg/ffprobe; on failure show the command and stderr."""
    cmd = [str(c) for c in cmd]
    if THREADS and cmd[0] == "ffmpeg":
        cmd = cmd[:-1] + ["-threads", str(THREADS), cmd[-1]]  # output option
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        die(f"command failed:\n  {' '.join(map(str, cmd))}\n{proc.stderr[-2000:]}")
    return proc.stdout


def check_tools():
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            die(f"{tool} not found on the PATH (on Windows: winget install Gyan.FFmpeg)")


def probe(path):
    """Return width, height, fps (Fraction), video duration (s) and whether audio is present."""
    info = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                           "-of", "json", path]))
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        die(f"no video stream in {path}")
    fps = Fraction(video.get("avg_frame_rate") or video["r_frame_rate"])
    if fps == 0:
        fps = Fraction(video["r_frame_rate"])
    duration = float(video.get("duration") or info["format"]["duration"])
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    return int(video["width"]), int(video["height"]), fps, duration, has_audio


def read_csv(path):
    """Read a CSV; apply the --path-map substitutions to the "path" column
    (e.g. manifests written on Colab, then used on a PC with the Drive folder synced)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for old, new in PATH_MAP:
            if r.get("path", "").startswith(old):
                r["path"] = str(Path(new) / r["path"][len(old):].lstrip("/\\"))
    return rows


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def is_true(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "si", "sì"}


def load_manifest(path, dataset):
    rows = read_csv(path)
    if not rows:
        die(f"empty manifest: {path}")
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        die(f"missing columns in the manifest: {missing}")
    rows = [r for r in rows if r["dataset"] == dataset]
    if not rows:
        die(f"no row with dataset = {dataset!r}")
    return rows


# --------------------------------------------------------------------------- select

def cmd_select(args):
    rows = load_manifest(args.manifest, args.dataset)
    tests = [r for r in rows if r["role"] == "test"]
    if "valid" in rows[0]:
        before = len(tests)
        tests = [r for r in tests if is_true(r["valid"])]
        print(f"'valid' filter: {before} -> {len(tests)} test clips")
    if args.min_dur > 0:
        # MOTIF works on 3 s windows: shorter clips give a single "padded" window.
        check_tools()
        before = len(tests)
        tests = [r for r in tests if probe(r["path"])[3] >= args.min_dur]
        print(f"duration filter >= {args.min_dur}s: {before} -> {len(tests)} test clips")

    attacks = args.attacks or sorted({r["attack"] for r in tests if r["attack"] != "real"})
    by_poi = defaultdict(lambda: defaultdict(list))
    for r in tests:
        if r["attack"] == "real" or r["attack"] in attacks:
            by_poi[r["poi"]][r["attack"]].append(r)

    def eligible(groups):
        return (len(groups["real"]) >= args.n_real
                and all(len(groups[a]) >= args.n_per_attack for a in attacks))

    pois = sorted(p for p, groups in by_poi.items() if eligible(groups))
    print(f"attacks: {attacks}")
    print(f"eligible identities: {len(pois)} of {len(by_poi)}")
    if len(pois) < args.n_poi:
        die(f"{args.n_poi} eligible identities needed, there are {len(pois)}: "
            "reduce --n-poi/--n-real/--n-per-attack or the --attacks list")

    rng = random.Random(args.seed)
    chosen = rng.sample(pois, args.n_poi)
    selection = []
    for poi in sorted(chosen):
        groups = by_poi[poi]
        picks = rng.sample(sorted(groups["real"], key=lambda r: r["video_id"]), args.n_real)
        for attack in attacks:
            picks += rng.sample(sorted(groups[attack], key=lambda r: r["video_id"]),
                                args.n_per_attack)
        selection += picks

    # Random playback order: call quality changes over time
    # and must not correlate with the label.
    rng.shuffle(selection)
    width = len(str(len(selection)))
    out = []
    for order, r in enumerate(selection, start=1):
        out.append({**r, "clip_id": f"c{order:0{width}d}", "order": order})

    fields = ["clip_id", "order"] + REQUIRED + [k for k in rows[0] if k not in REQUIRED]
    write_csv(Path(args.out), out, fields)
    counts = Counter(r["attack"] for r in out)
    print(f"selected {len(out)} clips from {args.n_poi} identities: {dict(counts)}")
    print(f"wrote {args.out}")


# --------------------------------------------------------------------------- build

def encode_segment(src, dst, width, height, fps, duration, has_audio, start=0.0):
    """Normalise a clip for the playlist: fixed resolution/fps, PCM 48 kHz stereo audio.

    Intermediates use PCM audio (no AAC encoder delay) and an exact duration of
    n_frames / fps, so the computed timeline matches the actual playlist.
    """
    frames = max(1, round(duration * fps))
    exact = frames / fps
    vf = (f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
          f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={fps}:start_time=0,format=yuv420p,"
          # some webcam sources start the video a few tenths of a second after the audio: start_time=0 fills
          # that gap with the first frame (as a player does), so the clip keeps every frame and stays in sync
          # with its audio; tpad repeats the last frame if the video ends early (-t cuts the rest)
          f"tpad=stop_mode=clone:stop_duration=1")
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", src]
    if has_audio:
        amap = "0:a:0"
    else:
        cmd += ["-f", "lavfi", "-i", f"anullsrc=r={AUDIO_RATE}:cl=stereo"]
        amap = "1:a:0"
    cmd += ["-map", "0:v:0", "-map", amap, "-vf", vf,
            "-af", f"aresample={AUDIO_RATE},apad",
            "-t", f"{float(exact):.6f}",
            "-c:v", "libx264", "-preset", PRESET, "-crf", "12",
            "-g", str(round(fps * 2)), "-bf", "0",
            "-c:a", "pcm_s16le", "-ar", str(AUDIO_RATE), "-ac", "2", dst]
    run(cmd)
    return float(exact)


def make_separator(dst, width, height, fps, seconds):
    frames = round(seconds * fps)
    exact = frames / fps
    run(["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", f"color=c={SEP_COLOR}:s={width}x{height}:r={fps}",
         "-f", "lavfi", "-i", f"sine=frequency={SEP_TONE_HZ}:sample_rate={AUDIO_RATE}",
         "-t", f"{float(exact):.6f}",
         "-c:v", "libx264", "-preset", PRESET, "-crf", "12", "-pix_fmt", "yuv420p",
         "-g", str(round(fps * 2)), "-bf", "0",
         "-c:a", "pcm_s16le", "-ar", str(AUDIO_RATE), "-ac", "2", dst])
    return float(exact)


def cmd_build(args):
    check_tools()
    selection = read_csv(args.selection)
    if not selection:
        die("empty selection")
    out = Path(args.out)
    clean_dir, seg_dir = out / "clean", out / "segments"
    clean_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    # 1) Clean reference versions.
    print("1/3 clean versions")
    fps_seen = []
    for r in selection:
        src = Path(r["path"])
        if not src.is_file():
            die(f"file not found: {src}")
        _, _, fps, dur, _ = probe(src)
        fps_seen.append(fps)
        dst = clean_dir / f"{r['clip_id']}.mp4"
        if dur <= args.max_dur:
            shutil.copy2(src, dst)  # no trimming: the clean version is the original
            r["trimmed"] = 0
        else:
            run(["ffmpeg", "-v", "error", "-y", "-i", src, "-t", str(args.max_dur),
                 "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", PRESET,
                 "-crf", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", dst])
            r["trimmed"] = 1
        r["clean_path"] = str(dst)
        print(f"  {r['clip_id']}  {r['attack']:<10} {dur:6.2f}s {'(trimmed)' if r['trimmed'] else ''}")

    # most frequent fps rounded to an integer: 29.9, 29.97 and 30 all count as 30
    # (webcams often record at a variable frame rate)
    fps = (Fraction(args.fps) if args.fps
           else Fraction(Counter(round(float(f)) for f in fps_seen).most_common(1)[0][0]))
    if len(set(fps_seen)) > 1:
        print(f"  warning: different fps across clips {sorted(set(map(str, fps_seen)))}; "
              f"the playlist uses {fps}")
    print(f"  playlist at {args.width}x{args.height}, {fps} fps")

    # 2) Normalised segments: warm-up, separators, clips.
    print("2/3 playlist segments")
    segments, timeline, t = [], [], 0.0
    sep = seg_dir / "separator.mkv"
    sep_dur = make_separator(sep, args.width, args.height, fps, args.sep_dur)

    warm_src = choose_warmup(args, selection)
    if warm_src is not None:
        warm = seg_dir / "warmup.mkv"
        w_dur = probe(warm_src)[3]
        loops = int(args.warmup // max(w_dur, 0.1)) + 1
        looped = seg_dir / "warmup_src.mkv"
        run(["ffmpeg", "-v", "error", "-y", "-stream_loop", str(loops), "-i", warm_src,
             "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", PRESET, "-crf", "10",
             "-c:a", "pcm_s16le", looped])
        has_audio = probe(looped)[4]
        d = encode_segment(looped, warm, args.width, args.height, fps, args.warmup, has_audio)
        segments.append(warm)
        timeline.append({"clip_id": "warmup", "order": 0, "start": 0.0, "end": d,
                         "duration": d, "path": str(warm_src)})
        t += d
        print(f"  warm-up {d:.1f}s from {Path(warm_src).name}")

    for r in sorted(selection, key=lambda r: int(r["order"])):
        segments.append(sep)
        t += sep_dur
        _, _, _, dur, has_audio = probe(r["clean_path"])
        dst = seg_dir / f"{r['clip_id']}.mkv"
        d = encode_segment(r["clean_path"], dst, args.width, args.height, fps, dur, has_audio)
        segments.append(dst)
        timeline.append({**r, "start": round(t, 6), "end": round(t + d, 6), "duration": d})
        t += d
    segments.append(sep)  # final separator: closes the last clip
    t += sep_dur

    # 3) Concatenation: video copied, audio in AAC.
    print("3/3 concatenation")
    list_file = seg_dir / "concat.txt"
    list_file.write_text("".join(
        "file '" + str(p.resolve()).replace("\\", "/").replace("'", "'\\''") + "'\n"
        for p in segments), encoding="utf-8")
    playlist = out / "playlist.mp4"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", playlist])

    meta = {"width": args.width, "height": args.height, "fps": str(fps),
            "sep_dur": sep_dur, "warmup": args.warmup if warm_src else 0,
            "total_expected": t, "total_playlist": probe(playlist)[3]}
    (out / "playlist_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    fields = ["clip_id", "order", "start", "end", "duration", "trimmed", "clean_path"] + REQUIRED
    write_csv(out / "timeline.csv", timeline, fields)
    write_csv(out / "selection_built.csv", selection,
              list(selection[0].keys()))
    drift = meta["total_playlist"] - t
    print(f"playlist: {playlist}  ({meta['total_playlist'] / 60:.1f} min, "
          f"offset with respect to the timeline {drift:+.3f}s)")
    if abs(drift) > 0.5:
        print("  warning: the playlist duration does not match the timeline")
    if meta["total_playlist"] > 38 * 60:
        print("  warning: over 38 minutes, it does not fit in a free Zoom call")
    print("The intermediates in segments/ can be deleted.")


def choose_warmup(args, selection):
    """Warm-up clip: a genuine video of a non-selected identity, if available."""
    if args.warmup <= 0:
        return None
    if args.warmup_clip:
        return args.warmup_clip
    if not args.manifest:
        return selection[0]["path"]
    chosen = {r["poi"] for r in selection}
    dataset = selection[0]["dataset"]
    pool = [r for r in load_manifest(args.manifest, dataset)
            if r["attack"] == "real" and r["poi"] not in chosen and Path(r["path"]).is_file()]
    if not pool:
        return selection[0]["path"]
    return random.Random(args.seed).choice(sorted(pool, key=lambda r: r["path"]))["path"]


# --------------------------------------------------------------------------- split

def green_scan(path, width, height, small_w=160):
    """For each frame: fraction of pure-green pixels. For frames with enough green it also stores
    the mask (bit-packed), so the video tile is later estimated only from frames recognised
    as separators and not from green content inside the clips."""
    small_h = max(2, round(small_w * height / width / 2) * 2)
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
         "-vf", f"scale={small_w}:{small_h}:flags=area", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    frame_bytes = small_w * small_h * 3
    fractions, masks = [], {}
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        img = np.frombuffer(buf, np.uint8).reshape(small_h, small_w, 3).astype(np.int16)
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        mask = (g > 150) & (r < 100) & (b < 100)
        frac = float(mask.mean())
        if frac > 0.02:
            masks[len(fractions)] = np.packbits(mask)
        fractions.append(frac)
    proc.wait()
    return np.array(fractions), masks, (small_w, small_h)


def full_res_frame(path, t, width, height):
    """A single full-resolution RGB frame at time t (seconds), or None."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-map", "0:v:0",
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) != width * height * 3:
        return None
    return np.frombuffer(proc.stdout, np.uint8).reshape(height, width, 3)


def find_runs(flags, min_len, max_gap):
    """Runs of True at least min_len frames long; gaps <= max_gap frames are merged."""
    runs, start, last = [], None, None
    for i, f in enumerate(flags):
        if f:
            if start is None:
                start = i
            elif i - last - 1 > max_gap:
                runs.append((start, last))
                start = i
            last = i
    if start is not None:
        runs.append((start, last))
    return [(s, e) for s, e in runs if e - s + 1 >= min_len]


def cmd_split(args):
    check_tools()
    timeline = [r for r in read_csv(args.timeline) if r["clip_id"] != "warmup"]
    timeline.sort(key=lambda r: int(r["order"]))
    width, height, fps, duration, _ = probe(args.recording)
    fps_f = float(fps)
    print(f"recording: {width}x{height}, {fps} fps, {duration / 60:.1f} min")

    print("scanning for green separators...")
    fractions, masks, (sw, sh) = green_scan(args.recording, width, height)
    if fractions.size == 0:
        die("no frame decoded")
    peak = np.percentile(fractions, 99.5)
    if peak < 0.02:
        die("no green separator found: was the sender's tile visible and pinned?")
    flags = fractions > 0.5 * peak
    runs = find_runs(flags, min_len=round(args.min_sep * fps_f), max_gap=round(0.1 * fps_f))
    print(f"separators found: {len(runs)} (expected {len(timeline) + 1})")

    # Video tile = bounding box of the green pixels during the separators.
    if args.crop:
        crop = args.crop
    elif args.no_crop:
        crop = None
    else:
        counts = np.zeros(sw * sh, dtype=np.int64)
        for s, e in runs:
            for i in range(s, e + 1):
                if i in masks:
                    counts += np.unpackbits(masks[i], count=sw * sh)
        counts = counts.reshape(sh, sw)
        ys, xs = np.nonzero(counts >= 0.5 * counts.max())
        x0, x1 = xs.min() * width / sw, (xs.max() + 1) * width / sw
        y0, y1 = ys.min() * height / sh, (ys.max() + 1) * height / sh
        # Full-resolution refinement on a frame in the middle of the longest separator.
        s, e = max(runs, key=lambda run: run[1] - run[0])
        full = full_res_frame(args.recording, (s + e) / 2 / fps_f, width, height)
        if full is not None:
            r, g, b = (full[..., k].astype(np.int16) for k in range(3))
            fy, fx = np.nonzero((g > 150) & (r < 100) & (b < 100))
            inside = (fx >= x0 - 16) & (fx <= x1 + 16) & (fy >= y0 - 16) & (fy <= y1 + 16)
            if inside.sum() > 0.5 * (x1 - x0) * (y1 - y0):
                x0, x1 = fx[inside].min(), fx[inside].max() + 1
                y0, y1 = fy[inside].min(), fy[inside].max() + 1
        cw, ch = int((x1 - x0) // 2 * 2), int((y1 - y0) // 2 * 2)
        crop = f"{cw}:{ch}:{int(x0)}:{int(y0)}"
    print(f"tile crop: {crop or 'none'}  (w:h:x:y)")

    if len(runs) == len(timeline) + 1:
        clips = [(runs[i][1] + 1, runs[i + 1][0] - 1) for i in range(len(runs) - 1)]
    else:
        clips = align_to_timeline(runs, timeline, fps_f)
        lost = [r["clip_id"] for c, r in zip(clips, timeline) if c is None]
        if len(lost) > max(2, len(timeline) // 10):
            durs = [f"{(runs[i + 1][0] - runs[i][1] - 1) / fps_f:.2f}" for i in range(len(runs) - 1)]
            die(f"found {len(runs) - 1} segments between separators, expected {len(timeline)}; "
                f"{len(lost)} clips could not be matched to the timeline.\n"
                f"durations found (s): {durs}\n"
                "Check that the recording covers the whole playlist (from the warm-up "
                "to the last separator) and that the sender's video was pinned full screen.")
        print(f"{len(runs)} separators instead of {len(timeline) + 1}: matched to the timeline; "
              f"clips without both separators are skipped: {', '.join(lost) or 'none'}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    guard = args.guard
    report = []
    for c, r in zip(clips, timeline):
        if c is None:   # a separator was not received (e.g. a freeze over it): the clip is not cut
            report.append({"clip_id": r["clip_id"], "attack": r["attack"], "poi": r["poi"],
                           "expected_s": round(float(r["duration"]), 3), "received_s": "", "diff_s": "",
                           "ok": 0, "rec_start_s": "", "rec_end_s": "", "path": ""})
            print(f"  {r['clip_id']}  expected {float(r['duration']):6.2f}s  LOST (separator missing)")
            continue
        s, e = c
        s2, e2 = s + guard, e - guard
        start, length = s2 / fps_f, (e2 - s2 + 1) / fps_f
        expected = float(r["duration"])
        diff = (e - s + 1) / fps_f - expected
        ok = abs(diff) <= args.tol
        dst = out / f"{r['clip_id']}.mp4"
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.4f}", "-i", args.recording,
               "-t", f"{length:.4f}", "-map", "0:v:0", "-map", "0:a?"]
        if crop:
            cmd += ["-vf", f"crop={crop}"]
        cmd += ["-c:v", "libx264", "-preset", PRESET, "-crf", "10", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", dst]
        run(cmd)
        report.append({"clip_id": r["clip_id"], "attack": r["attack"], "poi": r["poi"],
                       "expected_s": round(expected, 3),
                       "received_s": round((e - s + 1) / fps_f, 3),
                       "diff_s": round(diff, 3), "ok": int(ok),
                       "rec_start_s": round(s / fps_f, 3), "rec_end_s": round((e + 1) / fps_f, 3),
                       "path": str(dst)})
        print(f"  {r['clip_id']}  expected {expected:6.2f}s  received {(e - s + 1) / fps_f:6.2f}s"
              f"  {'ok' if ok else 'CHECK'}")

    write_csv(out / "split_report.csv", report, list(report[0].keys()))
    bad = sum(1 for r in report if not r["ok"])
    n_lost = sum(1 for r in report if not r["path"])
    print(f"{len(report) - bad}/{len(report)} clips within ±{args.tol}s"
          f"{f', {n_lost} lost' if n_lost else ''}; report in {out / 'split_report.csv'}")


def align_to_timeline(runs, timeline, fps_f, max_drift=4.0):
    """Matches the separators found to those of the playlist when some are missing (a freeze over a
    separator) or extra. Expected separator k starts where clip k-1 ends (k = 0: 2 s before clip 0);
    the offset between recording and playlist is tracked along the call, so the drift added by
    freezes does not accumulate. Returns, for each clip, (first frame, last frame) when both of its
    separators were found, otherwise None."""
    expected = [float(timeline[0]["start"]) - 2.0] + [float(r["end"]) for r in timeline]
    offset = runs[0][0] / fps_f - expected[0]
    match = {}                                   # expected separator -> (run, distance)
    for run in runs:
        t = run[0] / fps_f
        k = min(range(len(expected)), key=lambda j: abs(expected[j] + offset - t))
        d = t - offset - expected[k]
        if abs(d) > max_drift:
            continue                             # green inside a clip, not a separator
        if k not in match or abs(d) < match[k][1]:
            match[k] = (run, abs(d))
        offset += d
    clips = []
    for k in range(len(timeline)):
        if k in match and k + 1 in match:
            clips.append((match[k][0][1] + 1, match[k + 1][0][0] - 1))
        else:
            clips.append(None)
    return clips


# --------------------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=0,
                        help="threads per ffmpeg encoder (0 = automatic; 2 on PCs with little RAM)")
    parser.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW",
                        help="replace a path prefix in the CSVs, e.g. "
                             "/content/drive/MyDrive/deepfake_data=G:/Il mio Drive/deepfake_data")
    parser.add_argument("--preset", default="veryfast",
                        help="x264 preset: veryfast (default, fast) ... slow (slower)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("select", help="stratified clip selection")
    p.add_argument("--manifest", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--n-poi", type=int, default=8)
    p.add_argument("--n-real", type=int, default=2)
    p.add_argument("--n-per-attack", type=int, default=1)
    p.add_argument("--attacks", nargs="*", help="attack types to include (default: all)")
    p.add_argument("--min-dur", type=float, default=0.0,
                   help="minimum duration of the test clips in seconds (e.g. 4; requires ffprobe)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_select)

    p = sub.add_parser("build", help="clean versions + playlist + timeline")
    p.add_argument("--selection", required=True)
    p.add_argument("--manifest", help="used to choose the warm-up clip")
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", help="e.g. 25 or 30000/1001 (default: the most frequent among the clips)")
    p.add_argument("--max-dur", type=float, default=15.0)
    p.add_argument("--sep-dur", type=float, default=2.0)
    p.add_argument("--warmup", type=float, default=25.0, help="warm-up seconds (0 = none)")
    p.add_argument("--warmup-clip", help="video to use for the warm-up")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("split", help="split the receiver's recording")
    p.add_argument("--recording", required=True)
    p.add_argument("--timeline", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--crop", help="w:h:x:y of the video tile (default: automatic from the green)")
    p.add_argument("--no-crop", action="store_true")
    p.add_argument("--min-sep", type=float, default=1.0, help="minimum separator duration (s)")
    p.add_argument("--guard", type=int, default=2,
                   help="frames dropped at the start and end of each clip (transitions)")
    p.add_argument("--tol", type=float, default=0.3, help="duration tolerance (s)")
    p.set_defaults(func=cmd_split)

    args = parser.parse_args()
    global THREADS, PRESET, PATH_MAP
    THREADS = args.threads or None
    PRESET = args.preset
    for item in args.path_map:
        if "=" not in item:
            parser.error(f"--path-map expects OLD=NEW, got: {item}")
        PATH_MAP.append(tuple(item.split("=", 1)))
    args.func(args)


if __name__ == "__main__":
    main()
