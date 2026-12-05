"""Report figures for the MOTIF failure analysis (from the notebook CSVs).

Usage: python make_report_figures.py   (inside results/motif_failure)
Writes report_fig1_global_vs_mouth.png and report_fig2_errors.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ex = pd.read_csv(HERE / "failures_all.csv", dtype={"poi": str})
ATTACK_ORDER = ["real", "faceswap", "faceswap+lipsync+tts", "lipsync", "lipsync+tts", "avatar", "avatar+tts"]
COLORS = {"real": "#4c78a8", "faceswap": "#54a24b", "faceswap+lipsync+tts": "#2ca02c", "lipsync": "#e45756",
          "lipsync+tts": "#b22222", "avatar": "#f58518", "avatar+tts": "#c26f12"}

# Figure 1: global vs mouth branch (symlog axes: face-swaps reach z = -440)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (ds, g) in zip(axes, ex.groupby("dataset")):
    for att in ATTACK_ORDER:
        gg = g[g["attack"] == att]
        if len(gg):
            ax.scatter(gg["z_global"], gg["z_mouth"], s=14 if att != "real" else 22, alpha=0.7,
                       color=COLORS[att], label=f"{att} ({len(gg)})", edgecolor="none",
                       zorder=3 if att == "real" else 2)
    ax.axvline(g["thr_z_global"].iloc[0], color="k", lw=0.8, ls="--")
    ax.axhline(g["thr_z_mouth"].iloc[0], color="k", lw=0.8, ls="--")
    ax.set_xscale("symlog", linthresh=2)
    ax.set_yscale("symlog", linthresh=2)
    ax.set_xlabel("global z (3DMM)")
    ax.set_ylabel("mouth z (lip vertices)")
    ax.set_title(ds)
    ax.legend(fontsize=7, loc="lower right")
fig.suptitle("MOTIF: z per branch (symlog scale); dashed = dataset EER threshold. Lower-left = caught by both branches")
fig.tight_layout()
fig.savefig(HERE / "report_fig1_global_vs_mouth.png", dpi=160)

# Figure 2: (a) missed fakes per attack and branch; (b) false alarms on DeepSpeak genuine videos per script type
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1]})
rows = []
for (ds, att), g in ex[ex["y"] == 1].groupby(["dataset", "attack"]):
    rows.append({"label": f"{'DS' if ds == 'DeepSpeak' else 'FAV'} · {att}",
                 **{b: (g[f"err_z_{b}"] == "FN").mean() for b in ("global", "mouth", "motif")}, "n": len(g)})
R = pd.DataFrame(rows)
x = np.arange(len(R))
for k, (b, c) in enumerate((("global", "#4c78a8"), ("mouth", "#e45756"), ("motif", "#333333"))):
    ax1.bar(x + (k - 1) * 0.27, 100 * R[b], width=0.27, color=c, label={"global": "global", "mouth": "mouth",
                                                                          "motif": "fused (mean z)"}[b])
ax1.set_xticks(x, [f"{l}\n(n={n})" for l, n in zip(R["label"], R["n"])], rotation=35, ha="right", fontsize=8)
ax1.set_ylabel("fakes accepted as genuine (%)")
ax1.set_title("(a) Missed fakes at the EER threshold")
ax1.legend(fontsize=8)

ds_real = ex[(ex["dataset"] == "DeepSpeak") & (ex["y"] == 0)]
fp = ds_real.groupby("script_type").apply(lambda g: (g["err_z_motif"] == "FP").mean(), include_groups=False)
cnt = ds_real["script_type"].value_counts()
order = ["scripted-short", "scripted-long", "unscripted"]
ax2.bar(range(3), [100 * fp.get(o, 0) for o in order], color=["#9ecae9", "#6baed6", "#d62728"])
ax2.set_xticks(range(3), [f"{o}\n(n={cnt.get(o, 0)})" for o in order], fontsize=8)
ax2.set_ylabel("genuine flagged as fake (%)")
ax2.set_title("(b) DeepSpeak false alarms\n(references: 89% scripted-short)")
fig.tight_layout()
fig.savefig(HERE / "report_fig2_errors.png", dpi=160)
print("wrote report_fig1_global_vs_mouth.png and report_fig2_errors.png")
