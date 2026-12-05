"""Download from Hugging Face the videos MOTIF misclassified (plus one reference per identity).

Usage (inside results/motif_failure):
    python fetch_failures.py            # token: HF_TOKEN, .hf_token file (git-ignored) or prompt
    python fetch_failures.py --no-refs  # without reference videos
    python fetch_failures.py --n-refs 10   # all 10 references used by MOTIF

Creates videos/<dataset>_<identity>/{ref,FN,FP}/ and videos/index.csv.

One identity at a time (accepts 229, DeepSpeak_229 or id00495; several are allowed):
    python fetch_failures.py --poi 229 --n-refs 10   # download the 10 references of 229
    python fetch_failures.py --poi 229 --clean       # analysis done: back to 1 reference
Videos stay local only: do not upload them to the repo (dataset licences).
"""
import argparse
import getpass
import os
import re
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

HERE = Path(__file__).parent
REPOS = {"ds_zip": "faridlab/deepspeak_v2", "fav_zip": "GianRota03/deepspeak_v2"}
REF_PREFIX = "REF_"


def safe(s):
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", str(s))[:150]


def get_token():
    """HF token: HF_TOKEN variable, then the .hf_token file next to this script (git-ignored),
    then the login saved by `hf auth login`; otherwise ask for it."""
    f = HERE / ".hf_token"
    tok = os.environ.get("HF_TOKEN") or (f.read_text(encoding="utf-8").strip() if f.exists() else None)
    if not tok:
        from huggingface_hub import get_token as hf_saved_token
        tok = hf_saved_token()
    return tok or getpass.getpass("Hugging Face token (hidden): ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refs", action="store_true")
    ap.add_argument("--n-refs", type=int, default=1,
                    help="references to download per identity (MOTIF uses 10; default 1)")
    ap.add_argument("--poi", nargs="+", default=None,
                    help="only these identities, e.g. 229, DeepSpeak_229, id00495")
    ap.add_argument("--clean", action="store_true",
                    help="with --poi: delete the extra references and keep only the first one (downloads nothing)")
    args = ap.parse_args()
    out = HERE / "videos"
    if args.clean:
        if not args.poi:
            ap.error("--clean requires --poi")
        clean(out, args.poi)
        return
    token = get_token()
    fs = HfFileSystem(token=token)

    man = pd.concat([pd.read_csv(HERE / f, dtype=str).fillna("") for f in
                     ("manifest_deepspeak_B.csv", "manifest_fakeavceleb_B.csv")], ignore_index=True)
    err = pd.read_csv(HERE / "failures_all.csv", dtype={"poi": str})
    bad = err[err["err_z_motif"].isin(["FN", "FP"])].copy()
    rows = bad.merge(man[["dataset", "video_id", "source", "container", "member"]], on=["dataset", "video_id"])
    # Layout: videos/<dataset>_<identity>/{ref,FN,FP}/  (short names: Windows 260-character path limit)
    rows["folder"] = rows["err_z_motif"]
    rows["name"] = [f"{a}_z{z:+.2f}_{safe(str(v).split('__')[-1])}.mp4" for a, z, v in
                    zip(rows["attack"], rows["z_motif"], rows["video_id"])]
    if not args.no_refs:
        refs = man[(man["role"] == "reference") & man["poi"].isin(set(rows["poi"]))]
        refs = refs.groupby(["dataset", "poi"]).head(args.n_refs).copy()
        refs["folder"], refs["err_z_motif"] = "ref", "ref"
        refs["name"] = [f"{REF_PREFIX}{safe(v)}.mp4" for v in refs["video_id"]]
        rows = pd.concat([rows, refs], ignore_index=True)
    if args.poi:
        keep = rows["poi"].isin(args.poi) | (rows["dataset"] + "_" + rows["poi"]).isin(args.poi)
        if not keep.any():
            ap.error(f"identity not found among those with errors: {args.poi} "
                     f"(available: {', '.join(sorted(set(rows['dataset'] + '_' + rows['poi'])))})")
        rows = rows[keep].copy()

    rows["file"] = [str(out / f"{d}_{p}" / f / n) for d, p, f, n in
                    zip(rows["dataset"], rows["poi"], rows["folder"], rows["name"])]
    for f in rows["file"]:
        Path(f).parent.mkdir(parents=True, exist_ok=True)
    todo = rows[[not Path(f).exists() for f in rows["file"]]]
    print(f"{len(rows)} videos ({len(todo)} to download)")

    for src in ("ds_zip", "fav_zip"):
        for zp, grp in todo[todo["source"] == src].groupby("container"):
            with fs.open(f"datasets/{REPOS[src]}/{zp}", block_size=4 * 2 ** 20) as fh, zipfile.ZipFile(fh) as zf:
                for _, r in grp.iterrows():
                    Path(r["file"]).write_bytes(zf.read(r["member"]))
                    print("  ", Path(r["file"]).name, flush=True)
    vox = todo[todo["source"] == "vox"]
    for (shard, rg), grp in vox.assign(rg=vox["member"].str.split(":").str[0].astype(int),
                                       row=vox["member"].str.split(":").str[1].astype(int)).groupby(["container", "rg"]):
        want = dict(zip(grp["row"], grp["file"]))
        with fs.open(shard, block_size=4 * 2 ** 20) as fh:
            t = pq.ParquetFile(fh).read_row_group(int(rg), columns=["video"]).column(0).to_pylist()
        for i, f in want.items():
            Path(f).write_bytes(t[i])
            print("  ", Path(f).name, flush=True)

    if args.poi:   # partial download: keep the full index as it was
        print(f"done: {sorted(set(Path(f).parent.parent.name for f in rows['file']))}")
        return
    cols = ["folder", "dataset", "poi", "attack", "engine", "method", "script_type", "z_motif", "z_global",
            "z_mouth", "fps", "yaw_abs_mean", "video_id", "file"]
    rows[[c for c in cols if c in rows]].sort_values(["folder", "dataset", "z_motif"]).to_csv(out / "index.csv", index=False)
    print(f"done: {out} (index in videos/index.csv)")


def clean(out, pois):
    """Keep only the first reference in ref/ (the one downloaded by default)."""
    man = pd.concat([pd.read_csv(HERE / f, dtype=str).fillna("") for f in
                     ("manifest_deepspeak_B.csv", "manifest_fakeavceleb_B.csv")], ignore_index=True)
    refs = man[man["role"] == "reference"]
    first = {f"{REF_PREFIX}{safe(v)}.mp4" for v in refs.groupby(["dataset", "poi"]).head(1)["video_id"]}
    for d in sorted(out.iterdir()):
        if not d.is_dir() or not (d.name in pois or d.name.split("_", 1)[-1] in pois):
            continue
        gone = [f for f in (d / "ref").glob("*.mp4") if f.name not in first]
        for f in gone:
            f.unlink()
        print(f"{d.name}: deleted {len(gone)} references, {len(list((d / 'ref').glob('*.mp4')))} left")


if __name__ == "__main__":
    main()
