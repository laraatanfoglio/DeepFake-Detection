"""Re-score RTC test clips against references from another channel, from the cached features of the RTC run.

Same formulas as kaggle/full_architecture.ipynb (stage_sv / stage_cupid / stage_motif), no feature re-extraction.
Usage: python rescore_cross_reference.py <rtc_run dir (with cache/ and results.csv)> <manifest_refs.csv> <out csv> <MOTIF/motif/scoring.py>
The cache/ folder is the one in the architecture.zip of the RTC run (not in the repo: about 40 MB).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import importlib.util

RUN, MREF, OUT, MOTIF_SCORING = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
# only motif/scoring.py of the official repo (numpy + sklearn): the package __init__ pulls in the whole model
_spec = importlib.util.spec_from_file_location("motif_scoring", MOTIF_SCORING)
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
BranchReference = _mod.BranchReference
C = RUN / "cache"
R = pd.read_csv(RUN / "results.csv", dtype={"poi_id": str})
REF = pd.read_csv(MREF, dtype=str).fillna("")
THR = {"sv": -3.0, "cupid": -3.0, "motif": {"DeepSpeak": -1.5877, "FakeAVCeleb": -0.2198}, "antispoof": 0.539377513108639}


def ref_keys(ds, poi, src):
    g = REF[(REF["dataset"] == ds) & (REF["poi"] == poi)]
    if src == "meet":
        g = g[(g["valid"] == "True") & (g["path_rtc_meet"] != "")]
    return [f"{ds}__ref__{src}__{c}" for c in g["clip_id"]]


def loo_z(loo, s):
    return (s - np.mean(loo)) / max(np.std(loo, ddof=1), 1e-6)


def sv_z(refs, test):
    P = [C / "sv" / f"{k}.npy" for k in refs]
    Rm = np.stack([np.load(p) for p in P if p.exists()])
    S = Rm @ Rm.T
    loo = (S.sum(1) - np.diag(S)) / (len(Rm) - 1)
    return loo_z(loo, float((Rm @ np.load(C / "sv" / f"{test}.npy")).mean()))


def maxcos(a, b):
    return float(torch.mm(F.normalize(a, dim=1), F.normalize(b, dim=1).T).max())


def cupid_z(refs, test):
    fe = [torch.load(C / "cupid" / f"{k}.pt").float() for k in refs if (C / "cupid" / f"{k}.pt").exists()]
    loo = [maxcos(torch.cat(fe[:i] + fe[i + 1:]), fe[i]) for i in range(len(fe))]
    return loo_z(loo, maxcos(torch.cat(fe), torch.load(C / "cupid" / f"{test}.pt").float()))


_motif_ref = {}
def motif_z(refs, test):
    key = tuple(refs)
    if key not in _motif_ref:
        E = [dict(np.load(C / "motif" / f"{k}.npz")) for k in refs if (C / "motif" / f"{k}.npz").exists()]
        _motif_ref[key] = {b: BranchReference.enroll([e[f"{b}_emb"] for e in E]) for b in ("global", "mouth")}
    e = dict(np.load(C / "motif" / f"{test}.npz"))
    return 0.5 * sum(_motif_ref[key][b].calibrated_score(e[f"{b}_emb"]) for b in ("global", "mouth"))


# test channel -> reference channel
COMBOS = {"meet_matched": ("meet", "meet"),     # validation: must reproduce the run
          "teams": ("teams", "clean"),                     # validation
          "teams_meetref": ("teams", "meet"),     # new
          "zoom_meetref": ("zoom", "meet")}       # new
rows = []
for name, (tcond, rsrc) in COMBOS.items():
    src = R[R["condition"] == tcond]
    for _, r in src.iterrows():
        refs = ref_keys(r["dataset"], r["poi_id"], rsrc)
        rows.append({"combo": name, "dataset": r["dataset"], "poi_id": r["poi_id"], "video_id": r["video_id"],
                     "attack": r["attack"], "label_video": r["label_video"], "label_audio": r["label_audio"],
                     "sv_z": sv_z(refs, r["fkey"]), "antispoof_p": r["antispoof_p"],
                     "cupid_z": cupid_z(refs, r["fkey"]), "motif_z": motif_z(refs, r["fkey"])})
X = pd.DataFrame(rows)

# validation against the run
for name, cond in (("meet_matched", "meet_matched"), ("teams", "teams")):
    a = X[X["combo"] == name].set_index("video_id")
    b = R[R["condition"] == cond].set_index("video_id")
    for s in ("sv_z", "cupid_z", "motif_z"):
        print(f"check {name:12s} {s:8s} max |diff| = {np.nanmax(np.abs(a[s] - b.loc[a.index, s])):.2e}")

X["y"] = (X["label_video"] == "fake") | (X["label_audio"] == "fake")
X["fake_pred"] = ((X["sv_z"] < THR["sv"]) | (X["antispoof_p"] >= THR["antispoof"]) | (X["cupid_z"] < THR["cupid"])
                  | (X["motif_z"] <= X["dataset"].map(THR["motif"])))
X.to_csv(OUT, index=False)
print("saved", OUT)
