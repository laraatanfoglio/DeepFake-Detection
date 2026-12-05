"""End-to-end test of rtc_tool.py with synthetic videos and a simulated "call".

Creates fake videos, runs select -> build, simulates the receiver's recording
(playlist inside a tile of a 1920x1080 screen, 30 fps, heavily compressed,
with a few seconds before and after) and runs split. Finally it checks that every
clip was found with the right duration.

Usage (ffmpeg and ffprobe on the PATH):
    python test_rtc_tool.py <new_work_folder>
"""
import csv
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 2:
    sys.exit(__doc__)
WORK = Path(sys.argv[1])
TOOL = Path(__file__).with_name("rtc_tool.py")
THREADS = ["--threads", "2"]
WORK.mkdir(parents=True, exist_ok=False)
(WORK / "videos").mkdir()


def sh(*cmd):
    print("$", " ".join(map(str, cmd))[:160], flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


# 1) Synthetic videos: 3 identities, 2 references + 3 genuine + 2 faceswap + 2 lipsync each.
rows, i = [], 0
specs = ([("reference", "real")] * 2 + [("test", "real")] * 3
         + [("test", "faceswap")] * 2 + [("test", "lipsync")] * 2)
for poi in ("p1", "p2", "p3"):
    for role, attack in specs:
        i += 1
        dur = (i * 7) % 18 + 4  # 4..21 s: some get trimmed to 15 s
        f = WORK / "videos" / f"{poi}_{i}.mp4"
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=640x360:r=25:d={dur}"]
        if i % 4:  # one clip in 4 without audio
            cmd += ["-f", "lavfi", "-i", f"sine=frequency={200 + i * 10}:d={dur}",
                    "-c:a", "aac", "-shortest"]
        sh(*cmd, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "2", f)
        rows.append({"dataset": "TEST", "poi": poi, "video_id": f"v{i}", "path": str(f),
                     "role": role, "attack": attack,
                     "label_video": "real" if attack == "real" else "fake",
                     "label_audio": "real", "valid": 1})
with open(WORK / "manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

py = sys.executable
out = WORK / "work"
sh(py, TOOL, *THREADS, "select", "--manifest", WORK / "manifest.csv", "--dataset", "TEST",
   "--n-poi", "2", "--min-dur", "4", "--out", out / "selection.csv")
sh(py, TOOL, *THREADS, "build", "--selection", out / "selection.csv",
   "--manifest", WORK / "manifest.csv", "--out", out, "--warmup", "6")

# 2) Simulated "call": playlist in a 1600x900 tile inside a grey 1920x1080 screen,
#    at 30 fps, heavily compressed, with 3 s before and 2 s after, plus a dark-green
#    UI element that must not be mistaken for a separator.
rec = WORK / "recording.mkv"
sh("ffmpeg", "-v", "error", "-y",
   "-f", "lavfi", "-i", "color=c=0x202124:s=1920x1080:r=30:d=3600",
   "-itsoffset", "3", "-i", out / "playlist.mp4",
   "-filter_complex",
   "[1:v]scale=1600:900,fps=30[v];[0:v][v]overlay=100:60:eof_action=pass,"
   "drawbox=x=1500:y=900:w=380:h=150:color=0x4a8f3c:t=fill[o]",
   "-map", "[o]", "-map", "1:a", "-shortest",
   "-c:v", "libx264", "-crf", "30", "-preset", "veryfast", "-threads", "2", "-c:a", "aac", rec)
rec2 = WORK / "recording2.mkv"
sh("ffmpeg", "-v", "error", "-y", "-i", rec, "-vf", "tpad=stop_mode=clone:stop_duration=2",
   "-c:v", "libx264", "-crf", "30", "-preset", "veryfast", "-threads", "2", "-c:a", "copy", rec2)

sh(py, TOOL, *THREADS, "split", "--recording", rec2, "--timeline", out / "timeline.csv",
   "--out", out / "received" / "sim")

# 3) Final check.
with open(out / "received" / "sim" / "split_report.csv", newline="") as fh:
    report = list(csv.DictReader(fh))
with open(out / "selection.csv", newline="") as fh:
    expected = len(list(csv.DictReader(fh)))
ok = sum(int(r["ok"]) for r in report)
print(f"\nclips found: {len(report)}/{expected}, with correct duration: {ok}/{expected}")
print("TEST PASSED" if len(report) == expected == ok else "TEST FAILED")
sys.exit(0 if len(report) == expected == ok else 1)
