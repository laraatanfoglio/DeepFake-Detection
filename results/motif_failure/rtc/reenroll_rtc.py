"""Does adding call-received references fix MOTIF after a video call? (DeepSpeak, CPU only)

Preview with the existing RTC run, before recording references through real calls.

Data: cached MOTIF embeddings of the RTC clips (cache_motif/rtc/rtc__deepspeak__<cond>__<clip>.npz,
cond = clean / rtc_meet / rtc_teams / rtc_zoom) and of the identities' 10 clean references
(cache_motif/rtc/DeepSpeak__<video_id>.npz). Scoring = MOTIF's own code (whitening + LOO z).

Each of the 8 DeepSpeak identities has 2 genuine clips (two different recordings): 2-fold rotation.
Clip A goes into the references, clip B and the fakes are tested. Configurations:
- clean refs     : the original 10 clean references (what we have today)
- + same platform: 10 clean refs + clip A as received on the test platform
- + other platform: 10 clean refs + clip A as received on another platform (mean of the two)
- + all platforms: 10 clean refs + clip A as received on Meet, Teams and Zoom
Tested on the received clips of each platform and, as a check, on the clean clips.
Fakes generated from A's recording are dropped in that fold; fakes tested in both folds get
the mean of their two z-scores. FakeAVCeleb is skipped: its second genuine clip is an rvfa,
i.e. the same visual video, so it cannot be held out.

Outputs in reenroll/: scores.csv, summary.csv, fig.png.
"""
import importlib.util
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # results/motif_failure
CACHE = ROOT / "cache_motif" / "rtc"
OUT = HERE / "reenroll"
SCORING = ROOT.parents[2] / "MOTIF" / "motif" / "scoring.py"
BRANCHES = ("global", "mouth")
PLATFORMS = ("rtc_meet", "rtc_teams", "rtc_zoom")
THR_CLEAN = -1.5877                                  # DeepSpeak EER threshold of the clean Colab run

spec = importlib.util.spec_from_file_location("motif_scoring", SCORING)
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)
BranchReference = scoring.BranchReference

_emb = {}


def emb(name):
    if name not in _emb:
        path = CACHE / f"{name}.npz"
        if not path.exists():
            return None
        d = np.load(path)
        _emb[name] = {b: d[f"{b}_emb"] for b in BRANCHES}
    return _emb[name]


def clip(cond, clip_id):
    return emb(f"rtc__deepspeak__{cond}__{clip_id}")


def rec(video_id):
    nums = re.findall(r"\d+", video_id)
    return {nums[1]} if re.fullmatch(r"\d+-\d+", video_id) else set(nums[:2])


def enroll(embs):
    return {b: BranchReference.enroll([e[b] for e in embs]) for b in BRANCHES}


def zf(refs, e):
    return 0.5 * sum(refs[b].calibrated_score(e[b]) for b in BRANCHES)


def main():
    OUT.mkdir(exist_ok=True)
    R = pd.read_csv(HERE / "rtc_scores_motif.csv", dtype={"poi": str})
    R = R[R["dataset"] == "DeepSpeak"]
    clips = R[R["condition"] == "clean"][["clip_id", "poi", "video_id", "attack", "label_video"]]
    man = pd.read_csv(ROOT / "manifest_deepspeak_B.csv", dtype=str)
    refs_of = man[man["role"] == "reference"].groupby("poi")["video_id"].apply(list)

    rows, check = [], []
    for poi, g in clips.groupby("poi"):
        ref_embs = [emb(f"DeepSpeak__{v}") for v in refs_of[poi]]
        ref_embs = [e for e in ref_embs if e is not None]
        base = enroll(ref_embs)
        for _, c in g.iterrows():          # sanity check against the Kaggle run
            for cond in ("clean",) + PLATFORMS:
                e = clip(cond, c["clip_id"])
                old = R[(R["clip_id"] == c["clip_id"]) & (R["condition"] == cond)]["z_motif"]
                if e is not None and len(old):
                    check.append(zf(base, e) - old.iloc[0])
        reals = list(g.loc[g["label_video"] == "real", "clip_id"])
        if len(reals) != 2:
            continue
        for a, b in (reals, reals[::-1]):
            a_rec = rec(g.set_index("clip_id").loc[a, "video_id"])
            tests = g[(g["clip_id"] == b) | ((g["label_video"] == "fake") &
                                            np.array([not (rec(v) & a_rec) for v in g["video_id"]]))]
            received_a = {p: clip(p, a) for p in PLATFORMS}
            for test_cond in ("clean",) + PLATFORMS:
                configs = {"clean refs": [base]}
                if test_cond != "clean" and received_a[test_cond] is not None:
                    configs["+ same platform"] = [enroll(ref_embs + [received_a[test_cond]])]
                others = [p for p in PLATFORMS if p != test_cond and received_a[p] is not None]
                configs["+ other platform"] = [enroll(ref_embs + [received_a[p]]) for p in others]
                all_rx = [e for e in received_a.values() if e is not None]
                configs["+ all platforms"] = [enroll(ref_embs + all_rx)]
                for name, refs_list in configs.items():
                    for _, t in tests.iterrows():
                        e = clip(test_cond, t["clip_id"])
                        if e is None or not refs_list:
                            continue
                        rows.append({"poi": poi, "fold": a, "test": test_cond, "config": name,
                                     "clip_id": t["clip_id"], "attack": t["attack"],
                                     "y": int(t["label_video"] == "fake"),
                                     "z_motif": np.mean([zf(r, e) for r in refs_list])})

    print(f"sanity check vs Kaggle run: max |z difference| = {np.max(np.abs(check)):.2e} ({len(check)} clips)")
    S = pd.DataFrame(rows).groupby(["test", "config", "poi", "clip_id", "attack", "y"],
                                   as_index=False)["z_motif"].mean()
    S.to_csv(OUT / "scores.csv", index=False)

    order = ["clean refs", "+ same platform", "+ other platform", "+ all platforms"]
    summ = []
    for (test, name), g in S.groupby(["test", "config"]):
        re_, fk = g[g["y"] == 0], g[g["y"] == 1]
        summ.append({"test": test, "config": name, "n_real": len(re_), "n_fake": len(fk),
                     "AUC": roc_auc_score(g["y"], -g["z_motif"]),
                     "median_z_real": re_["z_motif"].median(), "median_z_fake": fk["z_motif"].median(),
                     "real_flagged@clean_thr": (re_["z_motif"] <= THR_CLEAN).mean(),
                     "fake_caught@clean_thr": (fk["z_motif"] <= THR_CLEAN).mean()})
    SUM = pd.DataFrame(summ)
    SUM["config"] = pd.Categorical(SUM["config"], order)
    SUM["test"] = pd.Categorical(SUM["test"], ("clean",) + PLATFORMS)
    SUM = SUM.sort_values(["test", "config"])
    SUM.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(SUM.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(PLATFORMS) + 1)
    w = 0.2
    for k, name in enumerate(order):
        sub = SUM[SUM["config"] == name].set_index("test")
        auc = [sub["AUC"].get(t, np.nan) for t in ("clean",) + PLATFORMS]
        fpr = [sub["real_flagged@clean_thr"].get(t, np.nan) for t in ("clean",) + PLATFORMS]
        axes[0].bar(x + (k - 1.5) * w, auc, w, label=name)
        axes[1].bar(x + (k - 1.5) * w, fpr, w, label=name)
    for ax, title in zip(axes, ("AUC (fused z)", "Genuine clips flagged as fake (clean-data threshold)")):
        ax.set_xticks(x, ["clean", "Meet", "Teams", "Zoom"])
        ax.set_xlabel("test clips")
        ax.set_title(title)
    axes[0].set_ylim(0.5, 1.0)
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(OUT / "fig.png", dpi=120)
    print("saved in", OUT)


if __name__ == "__main__":
    main()
