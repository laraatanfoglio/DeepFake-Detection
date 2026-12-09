"""Offline H.264 compression of the MOTIF-subset test videos, done locally instead of on Colab/Kaggle.

For every test video of the subset manifest (results/motif_failure/cupid_full/videos.csv) it reads the original
from its Hugging Face zip, re-encodes it with libx264 at each CRF (same command as compress() in
full_architecture_colab.ipynb: video only, audio copied, same resolution and frame rate) and writes
<key>__crf<q>.mp4, where key = <dataset>__<video_id> as in the notebook. The originals are deleted after encoding.
At the end everything goes into one flat zip, architecture_compressed_subset.zip: put it directly in MyDrive/trends/
and the Colab notebook (COMPRESS = [23, 40]) takes the videos from it instead of running ffmpeg.

Usage (HF token only as an environment variable, never written anywhere):
    PowerShell:  $env:HF_TOKEN = "hf_..."
    python colab/compress_subset_local.py [OUT_DIR] [--crf 23 40] [--workers 6]
Re-running skips the videos already encoded.
"""
import argparse
import os
import re
import shutil
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfFileSystem  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "results" / "motif_failure" / "cupid_full" / "videos.csv"
REPO = {"ds_zip": "faridlab/deepspeak_v2", "fav_zip": "GianRota03/deepspeak_v2"}


def safe(*parts):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", "__".join(parts))


def encode(orig, dst, q):
    part = dst.with_name(dst.name + ".part.mp4")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-threads", "2", "-i", str(orig), "-map", "0:v:0", "-map", "0:a?",
           "-c:v", "libx264", "-crf", str(q), "-preset", "medium", "-pix_fmt", "yuv420p",
           "-threads", "2", "-c:a", "copy", str(part)]
    ok, err = False, ""
    for attempt in range(3):
        try:
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=300)
            ok = r.returncode == 0
            err = r.stderr.decode(errors="replace")[-300:]
            break
        except subprocess.TimeoutExpired:
            err = "timeout"
            break
        except OSError as e:          # e.g. WinError 1455 (page file too small): wait for memory, then retry
            err = f"{type(e).__name__}: {e}"
            time.sleep(20)
    if ok:
        part.replace(dst)
    else:
        part.unlink(missing_ok=True)
    return ok, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(ROOT.parent / "compressed_subset"))
    ap.add_argument("--crf", type=int, nargs="+", default=[23, 40])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found in PATH")
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit('set HF_TOKEN first (PowerShell: $env:HF_TOKEN = "hf_...")')

    out = Path(a.out)
    vids, tmp = out / "videos", out / "originals"
    vids.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(MANIFEST, dtype=str).fillna("")
    T = M[M["role"] == "test"].copy()
    T["key"] = [safe(d, v) for d, v in zip(T["dataset"], T["video_id"])]
    T = T.drop_duplicates("key")
    T["todo"] = [any(not (vids / f"{k}__crf{q}.mp4").exists() for q in a.crf) for k in T["key"]]
    print(f"{len(T)} test videos ({T.groupby('dataset').size().to_dict()}), still to encode: {int(T['todo'].sum())}, "
          f"CRF {a.crf}, {a.workers} encoders -> {out}", flush=True)

    fs = HfFileSystem(token=os.environ["HF_TOKEN"])
    t0, failed, n_done = time.time(), [], 0
    with ThreadPoolExecutor(a.workers) as ex:
        for (source, zp), grp in T[T["todo"]].groupby(["source", "container"]):
            with fs.open(f"datasets/{REPO[source]}/{zp}", block_size=4 * 2 ** 20) as fh, zipfile.ZipFile(fh) as zf:
                origs = []
                for _, r in grp.iterrows():
                    o = tmp / f"{r['key']}.mp4"
                    try:
                        o.write_bytes(zf.read(r["member"]))
                        origs.append((r["key"], o))
                    except Exception as e:
                        failed.append((r["key"], "download", f"{type(e).__name__}: {e}"))
            jobs = {(k, q): ex.submit(encode, o, vids / f"{k}__crf{q}.mp4", q)
                    for k, o in origs for q in a.crf if not (vids / f"{k}__crf{q}.mp4").exists()}
            for (k, q), fut in jobs.items():
                ok, err = fut.result()
                if not ok:
                    failed.append((k, f"crf{q}", err))
            for _, o in origs:
                o.unlink(missing_ok=True)
            n_done += len(grp)
            print(f"  {zp}: {len(grp)} videos | {n_done}/{int(T['todo'].sum())} ({(time.time() - t0) / 60:.1f} min)",
                  flush=True)

    files = sorted(vids.glob("*__crf*.mp4"))
    expected = len(T) * len(a.crf)
    zpath = out / "architecture_compressed_subset.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:      # mp4 is already compressed
        for f in files:
            zf.write(f, f.name)
    print(f"\nencoded: {len(files)} / {expected} files, failed: {len(failed)}")
    for f in failed[:20]:
        print("  FAILED", *f)
    print(f"zip: {zpath} ({zpath.stat().st_size / 2 ** 20:.0f} MB) -> upload it to MyDrive/trends/ "
          f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
