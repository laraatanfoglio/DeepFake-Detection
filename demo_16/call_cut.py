#!/usr/bin/env python3
"""Cut the recording of a normal Meet call (tiled layout, one speaker at a time)
into one clip per turn, cropped to the speaker's tile, ready for
kaggle/full_architecture.ipynb with DATASET = "custom".

Steps:
  tiles    finds the participants' tiles            -> tiles.csv + tiles_preview.png
  segment  finds the speaking turns (silence gaps)  -> segments.csv
  cut      crops tile + turn for every row of turns -> <out>/<poi>/<role>/<clip>.mp4 + labels.csv

Example:
  python call_cut.py tiles rec_call1.mkv --out tiles_call1.csv     # then rename tile1/2/3 to the POI names
  python call_cut.py segment rec_call1.mkv --out segments_call1.csv --turns turns_call1.csv
  python call_cut.py cut rec_call1.mkv --tiles tiles_call1.csv --segments segments_call1.csv \
      --turns turns_call1.csv --out demo_custom --tag call1

Requirements: Python 3.9+, numpy, ffmpeg and ffprobe on the PATH.
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

COLORS = ["red", "lime", "blue", "yellow", "magenta", "cyan", "orange", "white"]
LABEL_FIELDS = ["file", "attack", "label_video", "label_audio"]
TURN_FIELDS = ["tile", "poi", "role", "attack", "label_video", "label_audio"]


# ----------------------------------------------------------------------------- utils
def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
                          "-show_format", str(path)], capture_output=True, text=True)
    if out.returncode != 0:
        die(f"ffprobe cannot read {path}: {out.stderr.strip()}")
    info = json.loads(out.stdout)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if v is None:
        die(f"{path}: no video stream")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    return int(v["width"]), int(v["height"]), float(info["format"]["duration"]), has_audio


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def even(x):
    return int(x) // 2 * 2


# ----------------------------------------------------------------------------- tiles
def grab_frame(path, t, sw, sh):
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-map", "0:v:0",
                        "-frames:v", "1", "-vf", f"scale={sw}:{sh}:flags=area",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    if len(r.stdout) != sw * sh * 3:
        return None
    return np.frombuffer(r.stdout, np.uint8).reshape(sh, sw, 3)


def shift_or(mask, k):
    """Binary dilation with a (2k+1)x(2k+1) square, numpy only."""
    out = mask.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def components(mask):
    """4-connected components: list of (area, y0, x0, y1, x1)."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            q = deque([(y, x)])
            seen[y, x] = True
            area, y0, x0, y1, x1 = 0, y, x, y, x
            while q:
                cy, cx = q.popleft()
                area += 1
                y0, y1, x0, x1 = min(y0, cy), max(y1, cy), min(x0, cx), max(x1, cx)
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            comps.append((area, y0, x0, y1, x1))
    return comps


def cmd_tiles(a):
    W, H, dur, _ = probe(a.recording)
    sw = 320
    sh = even(sw * H / W)
    frames = [f for t in np.linspace(dur * 0.05, dur * 0.95, a.samples)
              if (f := grab_frame(a.recording, t, sw, sh)) is not None]
    if not frames:
        die("no frame decoded")
    med = np.median(np.stack(frames).astype(np.int16), axis=0)
    # Background = the page colour: median of the top rows and of the side columns.
    border = np.concatenate([med[:3].reshape(-1, 3), med[:, :3].reshape(-1, 3), med[:, -3:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    fg = np.abs(med - bg).max(axis=2) > a.tol
    fg = ~shift_or(~shift_or(fg, 2), 2)          # closing: fill small holes (dark clothes, hair)
    tiles = []
    for area, y0, x0, y1, x1 in components(fg):
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if area < a.min_frac * sw * sh or bh < 0.12 * sh or not 0.5 < bw / bh < 3.5:
            continue                                  # icons, toolbar, captions
        tiles.append((y0, x0, bw, bh))
    tiles.sort(key=lambda t: (round(t[0] / (0.1 * sh)), t[1]))   # rows top to bottom, then left to right
    if not tiles:
        die("no tile found: pass the crop by hand in tiles.csv (name,x,y,w,h)")
    sx, sy = W / sw, H / sh
    rows = []
    for i, (y0, x0, bw, bh) in enumerate(tiles):
        x, y, w, h = x0 * sx, y0 * sy, bw * sx, bh * sy
        dx, dy = w * a.inset, h * a.inset             # skip rounded corners and the active-speaker border
        rows.append({"name": f"tile{i + 1}", "x": even(x + dx), "y": even(y + dy),
                     "w": even(w - 2 * dx), "h": even(h - 2 * dy), "color": COLORS[i % len(COLORS)]})
    write_csv(a.out, rows, ["name", "x", "y", "w", "h", "color"])
    boxes = ",".join(f"drawbox=x={r['x']}:y={r['y']}:w={r['w']}:h={r['h']}:color={r['color']}:t=8"
                     for r in rows)
    preview = Path(a.out).with_name(Path(a.out).stem + "_preview.png")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{dur / 2:.2f}", "-i", str(a.recording),
                    "-frames:v", "1", "-vf", boxes, str(preview)])
    print(f"recording {W}x{H}, {dur / 60:.1f} min; tiles found: {len(rows)}"
          + ("" if a.expect is None or a.expect == len(rows) else f"  (WARNING: expected {a.expect})"))
    for r in rows:
        print(f"  {r['name']:6s} {r['color']:8s} x={r['x']} y={r['y']} w={r['w']} h={r['h']}")
    print(f"\nOpen {preview}, then in {a.out} rename tile1/tile2/... to the person shown in that box\n"
          f"(the same names used in the 'tile' column of turns.csv). Wrong boxes: fix x,y,w,h by hand.")


# ----------------------------------------------------------------------------- segment
def load_audio(path, sr):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
                        "-ar", str(sr), "-f", "f32le", "-"], capture_output=True)
    if r.returncode != 0 or not r.stdout:
        die(f"cannot read the audio of {path}: {r.stderr.decode(errors='ignore').strip()}")
    return np.frombuffer(r.stdout, np.float32)


def runs_of(flags, max_gap):
    runs, start, last = [], None, None
    for i, f in enumerate(flags):
        if not f:
            continue
        if start is None:
            start = i
        elif i - last - 1 > max_gap:
            runs.append((start, last))
            start = i
        last = i
    if start is not None:
        runs.append((start, last))
    return runs


def cmd_segment(a):
    sr, hop = 16000, 0.02
    x = load_audio(a.recording, sr)
    n = len(x) // int(sr * hop)
    rms = np.sqrt((x[: n * int(sr * hop)].reshape(n, -1) ** 2).mean(axis=1))
    db = 20 * np.log10(rms + 1e-9)
    floor = max(np.percentile(db, 10), -90.0)
    peak = np.percentile(db, 99)
    thr = a.thr_db if a.thr_db is not None else max(floor + 6, peak - a.drop)
    runs = runs_of(db > thr, max_gap=round(a.min_gap / hop))
    dur = len(x) / sr
    segs = []
    for s, e in runs:
        t0, t1 = max(0.0, s * hop - a.pad), min(dur, (e + 1) * hop + a.pad)
        if t1 - t0 >= a.min_dur:
            segs.append({"n": len(segs) + 1, "start": f"{t0:.2f}", "end": f"{t1:.2f}", "dur": f"{t1 - t0:.1f}"})
    write_csv(a.out, segs, ["n", "start", "end", "dur"])
    print(f"audio {dur / 60:.1f} min, noise floor {floor:.0f} dB, peak {peak:.0f} dB, threshold {thr:.0f} dB")
    for s in segs:
        m, sec = divmod(float(s["start"]), 60)
        print(f"  {s['n']:3d}  {int(m):02d}:{sec:05.2f}  {s['dur']:>5s} s")
    msg = f"\n{len(segs)} turns found -> {a.out}"
    if a.turns:
        nt = len(read_csv(a.turns))
        msg += f"; turns.csv has {nt} rows" + ("  OK" if nt == len(segs) else "  -> MISMATCH, see below")
    print(msg)
    print("If the count is wrong: delete rows of failed/repeated turns, merge a turn split by a pause "
          "(keep the first start and the last end), or re-run with --min-gap / --drop. Then run 'cut'.")


# ----------------------------------------------------------------------------- cut
def cmd_cut(a):
    W, H, _, has_audio = probe(a.recording)
    tiles = {r["name"]: r for r in read_csv(a.tiles)}
    segs = read_csv(a.segments)
    turns = read_csv(a.turns)
    missing = [f for f in TURN_FIELDS if turns and f not in turns[0]]
    if missing:
        die(f"{a.turns}: missing columns {missing}")
    if len(segs) != len(turns):
        die(f"{len(segs)} segments but {len(turns)} turns: fix segments.csv (see 'segment' output) or turns.csv")
    unknown = sorted({t["tile"] for t in turns} - set(tiles))
    if unknown:
        die(f"tiles {unknown} not in {a.tiles} (names there: {sorted(tiles)})")
    out = Path(a.out)
    info, labels = [], []
    for i, (s, t) in enumerate(zip(segs, turns), 1):
        if t["role"] not in ("reference", "test"):
            die(f"turn {i}: role must be 'reference' or 'test', not {t['role']!r}")
        tl = tiles[t["tile"]]
        t0 = float(s["start"])
        d = min(float(s["end"]) - t0, a.max_dur)
        name = f"{t['poi']}_{a.tag}_{i:02d}.mp4"
        dst = out / t["poi"] / t["role"] / name
        print(f"  {i:3d}  {t0:7.1f}s {d:4.1f}s  tile={t['tile']:9s} -> {t['poi']}/{t['role']}/{name}  [{t['attack']}]")
        info.append({"file": name, "call": a.tag, "turn": i, "tile": t["tile"], "poi": t["poi"],
                     "role": t["role"], "attack": t["attack"], "start": f"{t0:.2f}", "dur": f"{d:.2f}",
                     "note": t.get("note", "")})
        labels.append({k: (name if k == "file" else t[k]) for k in LABEL_FIELDS})
        if a.dry_run:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.2f}", "-i", str(a.recording), "-t", f"{d:.2f}",
               "-map", "0:v:0", "-vf", f"crop={tl['w']}:{tl['h']}:{tl['x']}:{tl['y']},fps=25",
               "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"]
        cmd += (["-map", "0:a:0", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "1"] if has_audio else [])
        r = subprocess.run(cmd + [str(dst)], capture_output=True, text=True)
        if r.returncode != 0:
            die(f"ffmpeg failed on turn {i}: {r.stderr.strip()}")
    if a.dry_run:
        print("\n--dry-run: nothing written")
        return
    # labels.csv at the root of the custom folder (read by the notebook); rows of the same file are replaced.
    lab_path = out / "labels.csv"
    old = [r for r in read_csv(lab_path)] if lab_path.exists() else []
    new_files = {r["file"] for r in labels}
    write_csv(lab_path, [r for r in old if r["file"] not in new_files] + labels, LABEL_FIELDS)
    info_path = out / "clips_info.csv"
    old = [r for r in read_csv(info_path)] if info_path.exists() else []
    fields = ["file", "call", "turn", "tile", "poi", "role", "attack", "start", "dur", "note"]
    write_csv(info_path, [r for r in old if r["file"] not in new_files] + info, fields)
    print(f"\n{len(labels)} clips written under {out}; labels.csv and clips_info.csv updated")


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("tiles", help="find the participants' tiles")
    t.add_argument("recording")
    t.add_argument("--out", default="tiles.csv")
    t.add_argument("--expect", type=int, default=3, help="expected number of tiles (only a warning)")
    t.add_argument("--samples", type=int, default=15, help="frames sampled to build the median frame")
    t.add_argument("--tol", type=int, default=12, help="max colour distance from the page background")
    t.add_argument("--min-frac", type=float, default=0.03, help="min tile area, fraction of the frame")
    t.add_argument("--inset", type=float, default=0.03, help="crop this fraction inside each tile edge")
    t.set_defaults(func=cmd_tiles)

    s = sub.add_parser("segment", help="find the speaking turns from the silences")
    s.add_argument("recording")
    s.add_argument("--out", default="segments.csv")
    s.add_argument("--turns", help="turns.csv, only to compare the counts")
    s.add_argument("--min-gap", type=float, default=1.5, help="pauses shorter than this stay in the turn (s)")
    s.add_argument("--min-dur", type=float, default=3.0, help="drop sounds shorter than this (s)")
    s.add_argument("--pad", type=float, default=0.25, help="margin added before and after each turn (s)")
    s.add_argument("--drop", type=float, default=30.0, help="threshold = loud speech level minus this (dB)")
    s.add_argument("--thr-db", type=float, help="fixed threshold in dB (overrides --drop)")
    s.set_defaults(func=cmd_segment)

    c = sub.add_parser("cut", help="write one clip per turn")
    c.add_argument("recording")
    c.add_argument("--tiles", default="tiles.csv")
    c.add_argument("--segments", default="segments.csv")
    c.add_argument("--turns", required=True)
    c.add_argument("--out", required=True, help="custom dataset folder (CUSTOM_DIR of the notebook)")
    c.add_argument("--tag", required=True, help="call name used in the clip names, e.g. call1")
    c.add_argument("--max-dur", type=float, default=15.0, help="clips longer than this are trimmed (s)")
    c.add_argument("--dry-run", action="store_true", help="print the mapping, write nothing")
    c.set_defaults(func=cmd_cut)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
