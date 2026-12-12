#!/usr/bin/env python3
"""Self-test of call_cut.py on a synthetic call: Meet-like dark page, 3 moving tiles,
6 turns of sound (5 s) separated by 3 s of silence. Must print TEST PASSED.
Usage: python test_call_cut.py <empty work folder>"""
import csv
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILES = {"marco": (40, 40), "lara": (680, 40), "gianluca": (360, 385)}   # top-left corners, 560x315 each


def run(cmd):
    print("$", " ".join(map(str, cmd)))
    r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
    print(r.stdout[-2500:], r.stderr[-1500:])
    if r.returncode != 0:
        sys.exit(f"TEST FAILED: exit code {r.returncode}")
    return r.stdout


def main():
    work = Path(sys.argv[1] if len(sys.argv) > 1 else "call_cut_selftest").resolve()
    work.mkdir(parents=True, exist_ok=True)
    rec = work / "rec.mkv"
    inputs = ["-f", "lavfi", "-i", "color=c=0x202124:s=1280x720:r=25:d=48"]
    for i, _ in enumerate(TILES):
        inputs += ["-f", "lavfi", "-i", f"testsrc2=s=560x315:r=25:d=48,hue=h={i * 120}"]
    inputs += ["-f", "lavfi", "-i", "aevalsrc=0.3*sin(2*PI*440*t)*lt(mod(t\\,8)\\,5):s=48000:d=48"]
    chain, last = [], "0:v"
    for i, (x, y) in enumerate(TILES.values()):
        chain.append(f"[{last}][{i + 1}:v]overlay={x}:{y}[v{i}]")
        last = f"v{i}"
    run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(chain), "-map", f"[{last}]",
         "-map", f"{len(TILES) + 1}:a", "-c:v", "libx264", "-crf", "20", "-c:a", "aac", rec])

    tiles_csv, segs_csv, turns_csv = work / "tiles.csv", work / "segments.csv", work / "turns.csv"
    run([sys.executable, HERE / "call_cut.py", "tiles", rec, "--out", tiles_csv])
    rows = list(csv.DictReader(open(tiles_csv, encoding="utf-8")))
    assert len(rows) == 3, f"expected 3 tiles, found {len(rows)}"
    # name the tiles from their position, as a person would do looking at the preview
    for r in rows:
        cx, cy = int(r["x"]) + int(r["w"]) / 2, int(r["y"]) + int(r["h"]) / 2
        r["name"] = min(TILES, key=lambda n: (TILES[n][0] + 280 - cx) ** 2 + (TILES[n][1] + 157 - cy) ** 2)
        x0, y0 = TILES[r["name"]]
        assert abs(int(r["x"]) - x0) < 40 and abs(int(r["y"]) - y0) < 40, f"tile {r} badly placed"
    with open(tiles_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    names = list(TILES)
    turns = [{"tile": names[i % 3], "poi": names[i % 3], "role": "reference" if i < 3 else "test",
              "attack": "real" if i < 5 else "faceswap", "label_video": "real" if i < 5 else "fake",
              "label_audio": "real", "note": ""} for i in range(6)]
    with open(turns_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(turns[0]))
        w.writeheader()
        w.writerows(turns)

    run([sys.executable, HERE / "call_cut.py", "segment", rec, "--out", segs_csv, "--turns", turns_csv])
    segs = list(csv.DictReader(open(segs_csv, encoding="utf-8")))
    assert len(segs) == 6, f"expected 6 turns, found {len(segs)}"
    for i, s in enumerate(segs):
        assert abs(float(s["start"]) - 8 * i) < 0.5 and abs(float(s["dur"]) - 5.5) < 0.6, f"turn {s} off"

    out = work / "custom"
    run([sys.executable, HERE / "call_cut.py", "cut", rec, "--tiles", tiles_csv, "--segments", segs_csv,
         "--turns", turns_csv, "--out", out, "--tag", "call1"])
    clips = sorted(out.glob("*/*/*.mp4"))
    assert len(clips) == 6, f"expected 6 clips, found {len(clips)}"
    labels = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    assert len(labels) == 6 and labels[5]["attack"] == "faceswap"
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(clips[0])],
                          capture_output=True, text=True).stdout.strip()
    print("first clip:", clips[0].relative_to(out), info)
    assert info.endswith("25/1"), "clip is not 25 fps"
    print("\nTEST PASSED")


if __name__ == "__main__":
    main()
