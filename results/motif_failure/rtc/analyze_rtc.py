"""MOTIF RTC analysis: the same clips before (clean) and after the call (Meet, Teams, Zoom).

Usage: python analyze_rtc.py   (inside results/motif_failure/rtc)
Reads rtc_scores_motif.csv (Kaggle) and ../failures_all.csv (EER thresholds of the Colab run on clean data).
Writes rtc_auc.csv, rtc_errors.csv, rtc_shift.csv, rtc_stats_corr.csv and report_fig3_rtc.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).parent
BRANCHES = ["z_global", "z_mouth", "z_motif"]
CONDS = ["clean", "rtc_meet", "rtc_teams", "rtc_zoom"]
NAMES = {"clean": "original", "rtc_meet": "Meet", "rtc_teams": "Teams", "rtc_zoom": "Zoom"}
SETS = {"deepspeak": "DeepSpeak", "fakeavceleb": "FakeAVCeleb"}
rng = np.random.default_rng(0)

R = pd.read_csv(HERE / "rtc_scores_motif.csv", dtype={"clip_id": str})
ev = pd.read_csv(HERE.parent / "failures_all.csv", dtype={"poi": str})
THR = {s.lower(): {b: ev.loc[ev["dataset"] == s, f"thr_{b}"].iloc[0] for b in BRANCHES} for s in SETS.values()}
R = R[R["attack"] != "rvfa"].copy()          # rvfa (genuine video, cloned voice) is only a control
R["fake"] = (R["label_video"] == "fake").astype(int)


def auc_ci(y, s, n=2000):
    """AUC with 95% bootstrap CI (s = -z: low z = fake)."""
    y, s = np.asarray(y), np.asarray(s)
    boots = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        pos, neg = s[i][y[i] == 1], s[i][y[i] == 0]
        if len(pos) and len(neg):   # Mann-Whitney AUC (fast, ties count half)
            boots.append(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))
    return roc_auc_score(y, s), *np.percentile(boots, [2.5, 97.5])


# 1. AUC per dataset, condition and branch
auc = []
for (st, c), g in R.groupby(["set", "condition"]):
    for b in BRANCHES:
        a, lo, hi = auc_ci(g["fake"], -g[b])
        auc.append({"set": st, "condition": c, "branch": b, "n_real": (g["fake"] == 0).sum(),
                    "n_fake": g["fake"].sum(), "AUC": a, "AUC_lo": lo, "AUC_hi": hi})
auc = pd.DataFrame(auc)
auc.to_csv(HERE / "rtc_auc.csv", index=False)

# 2. Errors at the EER threshold set on clean data (the one used in practice)
R["pred_fake"] = [z < THR[s]["z_motif"] for s, z in zip(R["set"], R["z_motif"])]
err = (R.groupby(["set", "condition", "label_video"])["pred_fake"].agg(["mean", "size"])
       .rename(columns={"mean": "frac_pred_fake", "size": "n"}).reset_index())
err.to_csv(HERE / "rtc_errors.csv", index=False)

# 3. z shift with respect to the same clean clip
clean = R[R["condition"] == "clean"].set_index(["set", "clip_id"])
X = R[R["condition"] != "clean"].copy()
for b in BRANCHES:
    X[f"d_{b}"] = X[b].values - clean[b].reindex(list(zip(X["set"], X["clip_id"]))).values
shift = (X.groupby(["set", "condition", "label_video"])[[f"d_{b}" for b in BRANCHES]]
         .median().reset_index())
shift.to_csv(HERE / "rtc_shift.csv", index=False)

# 4. Shift vs WebRTC statistics (Meet and Teams only: the Zoom web client does not expose them)
corr = []
for st, g in X.groupby("set"):
    for c in ["height_mean", "fps_mean", "kbps_mean", "freeze_s", "res_changes"]:
        h = g[[c, "d_z_motif"]].dropna()
        if len(h) > 8 and h[c].nunique() > 1:
            r, p = spearmanr(h[c], h["d_z_motif"])
            corr.append({"set": st, "stat": c, "n": len(h), "spearman": r, "p": p})
corr = pd.DataFrame(corr)
corr.to_csv(HERE / "rtc_stats_corr.csv", index=False)

pd.set_option("display.width", 160)
print("AUC (z_motif):")
print(auc[auc["branch"] == "z_motif"].pivot(index="set", columns="condition", values="AUC").round(3)[CONDS])
print("\nFraction classified as fake at the clean-data threshold:")
print(err.pivot_table(index=["set", "label_video"], columns="condition", values="frac_pred_fake").round(2)[CONDS])
print("\nMedian z shift with respect to the original:")
print(shift.round(2).to_string(index=False))
print("\nCorrelation z_motif shift - WebRTC statistics:")
print(corr.round(3).to_string(index=False))

# Figure 3: (a) z_motif per condition, genuine vs fake, with clean-data threshold; (b) AUC per condition
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1]})
for ax, (st, g) in zip(axes[:2], R.groupby("set")):
    for k, (lab, col) in enumerate([("real", "#4c78a8"), ("fake", "#e45756")]):
        data = [g.loc[(g["condition"] == c) & (g["label_video"] == lab), "z_motif"] for c in CONDS]
        pos = np.arange(len(CONDS)) + (k - 0.5) * 0.36
        bp = ax.boxplot(data, positions=pos, widths=0.32, patch_artist=True, showfliers=False)
        for p in bp["boxes"]:
            p.set(facecolor=col, alpha=0.55)
        for i, d in enumerate(data):
            ax.scatter(np.full(len(d), pos[i]) + rng.uniform(-0.08, 0.08, len(d)), d, s=6, color=col,
                       alpha=0.7, zorder=3, label=lab if i == 0 else None)
    ax.axhline(THR[st]["z_motif"], color="k", lw=0.8, ls="--", label="threshold (clean data)")
    ax.set_yscale("symlog", linthresh=2)
    ax.set_xticks(range(len(CONDS)), [NAMES[c] for c in CONDS])
    ax.set_ylabel("MOTIF z (fused)")
    ax.set_title(SETS[st])
    ax.legend(fontsize=7, loc="lower left")
ax = axes[2]
for st, mk in [("deepspeak", "o"), ("fakeavceleb", "s")]:
    a = auc[(auc["set"] == st) & (auc["branch"] == "z_motif")].set_index("condition").loc[CONDS]
    x = np.arange(len(CONDS))
    ax.errorbar(x, a["AUC"], yerr=[a["AUC"] - a["AUC_lo"], a["AUC_hi"] - a["AUC"]], marker=mk,
                capsize=3, label=SETS[st])
ax.axhline(0.5, color="grey", lw=0.8, ls=":")
ax.set_xticks(range(len(CONDS)), [NAMES[c] for c in CONDS])
ax.set_ylim(0.3, 1.02)
ax.set_ylabel("AUC (95% CI)")
ax.set_title("AUC before and after the call")
ax.legend(fontsize=8)
fig.suptitle("MOTIF on the same clips before and after a video call")
fig.tight_layout()
fig.savefig(HERE / "report_fig3_rtc.png", dpi=160)
print("\nfigure:", HERE / "report_fig3_rtc.png")
