"""Re-enrol DeepSpeak identities with some unscripted references (MOTIF, CPU only).

Question: are MOTIF's false alarms on genuine *unscripted* videos a coverage problem,
i.e. do they disappear when the reference set also contains spontaneous speech?

Uses the cached MOTIF embeddings (cache_motif/*.npz, one per video) and MOTIF's own
scoring code (whitening + leave-one-out z), loaded from ../../../MOTIF/motif/scoring.py.

Design (2-fold rotation, per identity with >= 2 unscripted genuine test videos):
- split the identity's unscripted genuine test videos into two halves A and B;
- fold A: references = the original 10 with |A| scripted refs swapped for A ("replace",
  same reference budget) or the original 10 plus A ("add"); test on everything else;
  fakes generated from a recording in A are dropped (same rule as the manifest);
- fold B: the same with the halves swapped.
Every unscripted video is tested exactly once, by references that never saw it; videos
tested in both folds get the mean of their two z-scores. The baseline is the original
enrolment scored on exactly the same videos. Identities with < 2 unscripted genuine
videos keep their original references in every configuration.

Errors are counted at each configuration's own dataset-level EER threshold (as in the
failure analysis): re-enrolling changes the z scale, so a fixed threshold is meaningless.

Outputs in reenroll/: reenroll_scores.csv (one row per test video and configuration),
reenroll_summary.csv, reenroll_calibration.csv, reenroll_fig.png.
"""
import importlib.util
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache_motif"
OUT = HERE / "reenroll"
SCORING = HERE.parents[2] / "MOTIF" / "motif" / "scoring.py"
SEED = 0
BRANCHES = ("global", "mouth")

spec = importlib.util.spec_from_file_location("motif_scoring", SCORING)
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)
BranchReference = scoring.BranchReference

_emb = {}


def emb(video_id):
    if video_id not in _emb:
        d = np.load(CACHE / f"DeepSpeak__{video_id}.npz")
        _emb[video_id] = {b: d[f"{b}_emb"] for b in BRANCHES}
    return _emb[video_id]


def rec(video_id):
    """Recording numbers in a DeepSpeak id: real '227-12506' -> {12506};
    fake 'facefusion-12507-10648' -> {12507, 10648}."""
    nums = re.findall(r"\d+", video_id)
    return {nums[1]} if re.fullmatch(r"\d+-\d+", video_id) else set(nums[:2])


def enroll(ref_ids):
    return {b: BranchReference.enroll([emb(v)[b] for v in ref_ids]) for b in BRANCHES}


def score(refs, video_id):
    z = {b: refs[b].calibrated_score(emb(video_id)[b]) for b in BRANCHES}
    return z["global"], z["mouth"], 0.5 * (z["global"] + z["mouth"])


def eer_threshold(y, s):
    """Threshold on s (higher = more fake) where FPR ~ FNR."""
    fpr, tpr, thr = roc_curve(y, s)
    return thr[np.argmin(np.abs(fpr - (1 - tpr)))]


def main():
    OUT.mkdir(exist_ok=True)
    man = pd.read_csv(HERE / "manifest_deepspeak_B.csv", dtype=str).fillna("")
    old = pd.read_csv(HERE / "scores_motif.csv", dtype={"poi": str, "video_id": str})
    old = old[old["dataset"] == "DeepSpeak"]
    man = man[man["poi"].isin(old["poi"].unique())]
    man = man[[(CACHE / f"DeepSpeak__{v}.npz").exists() for v in man["video_id"]]]
    # same test videos as the failure analysis (the run capped genuine tests at 8 per identity)
    man = man[(man["role"] == "reference") | man["video_id"].isin(old["video_id"])]
    rng = np.random.default_rng(SEED)

    rows, calib, check = [], [], []
    for poi, g in man.groupby("poi"):
        refs0 = list(g.loc[g["role"] == "reference", "video_id"])
        tests = g[g["role"] == "test"]
        base = enroll(refs0)
        calib.append({"poi": poi, "config": "baseline", "fold": "", **{
            f"loo_std_{b}": base[b].std for b in BRANCHES}})
        for _, t in tests.iterrows():   # sanity check against the Colab run
            zg, zm, zf = score(base, t["video_id"])
            check.append(zf - old.loc[old["video_id"] == t["video_id"], "z_motif"].iloc[0])

        uns = list(tests.loc[(tests["attack"] == "real") & (tests["script_type"] == "unscripted"), "video_id"])
        uns = list(rng.permutation(uns))
        scripted_refs = [v for v in refs0 if g.set_index("video_id").loc[v, "script_type"] != "unscripted"]
        if len(uns) >= 2:
            half = (len(uns) + 1) // 2
            folds = {"A": (uns[:half], uns[half:]), "B": (uns[half:], uns[:half])}
        else:
            folds = {"-": ([], uns)}

        for fold, (new_refs, held_out) in folds.items():
            new_rec = set().union(*[rec(v) for v in new_refs]) if new_refs else set()
            is_fake = dict(zip(tests["video_id"], tests["label_video"] == "fake"))
            test_ids = [v for v in tests["video_id"]
                        if v not in new_refs and not (is_fake[v] and rec(v) & new_rec)]
            drop = list(rng.permutation(scripted_refs))[:len(new_refs)]
            configs = {"baseline": base}
            if new_refs:
                configs["replace"] = enroll([v for v in refs0 if v not in drop] + new_refs)
                configs["add"] = enroll(refs0 + new_refs)
            else:
                configs["replace"] = configs["add"] = base
            for name, refs in configs.items():
                if name != "baseline" and new_refs:
                    calib.append({"poi": poi, "config": name, "fold": fold, **{
                        f"loo_std_{b}": refs[b].std for b in BRANCHES}})
                for v in test_ids:
                    t = tests.set_index("video_id").loc[v]
                    zg, zm, zf = score(refs, v)
                    rows.append({"poi": poi, "config": name, "fold": fold, "video_id": v,
                                 "attack": t["attack"], "script_type": t["script_type"],
                                 "label_video": t["label_video"], "reenrolled": bool(new_refs),
                                 "z_global": zg, "z_mouth": zm, "z_motif": zf})

    print(f"sanity check vs Colab run: max |z difference| = {np.max(np.abs(check)):.2e}")
    S = pd.DataFrame(rows)
    # one row per (config, video): mean over the folds in which the video was tested
    S = (S.groupby(["config", "poi", "video_id", "attack", "script_type", "label_video", "reenrolled"],
                   as_index=False)[["z_global", "z_mouth", "z_motif"]].mean())
    S["y"] = (S["label_video"] == "fake").astype(int)

    summary = []
    for name, g in S.groupby("config"):
        out = {"config": name, "n_real": int((g["y"] == 0).sum()), "n_fake": int(g["y"].sum())}
        for b in ("z_global", "z_mouth", "z_motif"):
            out[f"AUC_{b[2:]}"] = roc_auc_score(g["y"], -g[b])
        thr = eer_threshold(g["y"], -g["z_motif"])
        pred = -g["z_motif"] >= thr
        out["EER_thr_z"] = -thr
        out["FN"] = int(((g["y"] == 1) & ~pred).sum())
        out["FP"] = int(((g["y"] == 0) & pred).sum())
        for st in ("scripted-short", "scripted-long", "unscripted"):
            m = (g["y"] == 0) & (g["script_type"] == st)
            out[f"FP_{st}"] = f"{int((m & pred).sum())}/{int(m.sum())}"
        m = g["reenrolled"]
        out["AUC_motif_reenrolled_ids"] = roc_auc_score(g.loc[m, "y"], -g.loc[m, "z_motif"])
        u = (g["y"] == 0) & (g["script_type"] == "unscripted")
        s = (g["y"] == 0) & (g["script_type"] != "unscripted")
        out["median_z_unscripted_real"] = g.loc[u, "z_motif"].median()
        out["median_z_scripted_real"] = g.loc[s, "z_motif"].median()
        # how far unscripted genuine videos sit from the scripted ones, in units of the scripted spread
        out["unscripted_gap_robust"] = ((g.loc[s, "z_motif"].median() - g.loc[u, "z_motif"].median())
                                         / (g.loc[s, "z_motif"].quantile(.75) - g.loc[s, "z_motif"].quantile(.25)))
        summary.append(out)
    SUM = pd.DataFrame(summary).set_index("config").loc[["baseline", "replace", "add"]]
    S.to_csv(OUT / "reenroll_scores.csv", index=False)
    SUM.to_csv(OUT / "reenroll_summary.csv")
    CAL = pd.DataFrame(calib)
    CAL.to_csv(OUT / "reenroll_calibration.csv", index=False)
    pd.set_option("display.width", 220)
    print(SUM.round(3).T.to_string())
    print("\nmedian LOO std per configuration (re-enrolled identities):")
    print(CAL[CAL["poi"].isin(S.loc[S["reenrolled"], "poi"].unique())]
          .groupby("config")[["loo_std_global", "loo_std_mouth"]].median().round(4).to_string())
    print("\nfakes missed per attack at the EER threshold:")
    fn = {}
    for name, g in S.groupby("config"):
        thr = SUM.loc[name, "EER_thr_z"]
        fk = g[g["y"] == 1]
        fn[name] = fk.groupby("attack").apply(lambda a: f"{int((a['z_motif'] > thr).sum())}/{len(a)}",
                                               include_groups=False)
    print(pd.DataFrame(fn)[["baseline", "replace", "add"]].to_string())

    # figure: z of genuine videos per identity, original vs re-enrolled, with each EER threshold
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    ids = sorted(S["poi"].unique())
    for ax, name in zip(axes, ("baseline", "replace")):
        g = S[(S["config"] == name) & (S["y"] == 0)]
        for lab, mk, col, off, sel in (
                ("scripted genuine", "o", "tab:blue", -0.15, g["script_type"] != "unscripted"),
                ("unscripted genuine", "s", "tab:orange", 0.15, g["script_type"] == "unscripted")):
            x = [ids.index(p) + off for p in g.loc[sel, "poi"]]
            ax.scatter(x, g.loc[sel, "z_motif"], marker=mk, s=22, color=col, alpha=0.8, label=lab)
        ax.axhline(SUM.loc[name, "EER_thr_z"], color="k", lw=0.9, ls="--",
                   label=f"EER threshold ({SUM.loc[name, 'EER_thr_z']:.2f})")
        ax.set_xticks(range(len(ids)), [p + ("*" if p in set(S.loc[S["reenrolled"], "poi"]) else "") for p in ids])
        ax.set_xlabel("DeepSpeak identity (* = re-enrolled)")
        ax.set_title({"baseline": f"Original references: FP {SUM.loc['baseline', 'FP']}",
                      "replace": f"Some refs swapped for unscripted: FP {SUM.loc['replace', 'FP']}"}[name])
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("z_motif of genuine videos (below the line = flagged)")
    axes[0].set_ylim(bottom=max(S.loc[S["y"] == 0, "z_motif"].min() - 0.5, -12))
    plt.tight_layout()
    plt.savefig(OUT / "reenroll_fig.png", dpi=120)
    print("\nsaved in", OUT)


if __name__ == "__main__":
    main()
