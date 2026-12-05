"""Per-identity sheet: every test video with the z-scores of both branches, the fused z and the MOTIF
outcome, plus CUPID z and outcome when results are available in cupid/ (see import_cupid.py).

Usage: python make_poi_sheets.py   (inside results/motif_failure)
Writes videos/<dataset>_<identity>/sheet.md for every identity of the failure analysis.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).parent
OUT = HERE / "videos"
OUTCOME = {("fake", True): "TP", ("fake", False): "**FN**", ("real", True): "**FP**", ("real", False): "TN"}


def f2(x):
    return "—" if pd.isna(x) else f"{x:+.2f}"


def eer_threshold(y, z):
    """Threshold on z (fake if z <= threshold) where false alarms and missed fakes are balanced."""
    fpr, tpr, thr = roc_curve(y, -np.asarray(z))
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return -thr[i]


def load_cupid():
    """All imported CUPID results, with the EER threshold recomputed per dataset over all identities."""
    files = sorted((HERE / "cupid").glob("cupid_*.csv"))
    if not files:
        return pd.DataFrame(), {}, {}
    C = pd.concat([pd.read_csv(f, dtype={"poi": str}) for f in files], ignore_index=True)
    C = C.dropna(subset=["cupid_z"]).drop_duplicates(["dataset", "video_id"], keep="last")
    thr, who = {}, {}
    for ds, g in C.groupby("dataset"):
        g = g[g["attack"] != "rvfa"]
        y = (g["label_video"] == "fake").astype(int)
        if y.nunique() == 2:
            thr[ds] = eer_threshold(y, g["cupid_z"])
        who[ds] = sorted(g["poi"].unique())
    return C, thr, who


def main():
    ev = pd.read_csv(HERE / "failures_all.csv", dtype={"poi": str})
    cal = pd.read_csv(HERE / "poi_calibration.csv", dtype={"poi": str})
    idx = pd.read_csv(OUT / "index.csv", dtype={"poi": str}) if (OUT / "index.csv").exists() else pd.DataFrame()
    local = {(r.dataset, r.video_id): f"{r.folder}/{Path(r.file).name}" for r in idx.itertuples() if r.folder != "ref"}
    C, cthr, cwho = load_cupid()

    def sigma_note(ds, branch, value):
        med = cal.loc[(cal["dataset"] == ds) & (cal["branch"] == branch), "loo_std"].median()
        return f"{value:.4f} (dataset median {med:.4f})"

    n = n_cupid = 0
    for (ds, poi), g in ev.groupby(["dataset", "poi"]):
        tg, tm, tf = g[["thr_z_global", "thr_z_mouth", "thr_z_motif"]].iloc[0]
        g = g.sort_values("z_motif").copy()
        g["gen"] = g["engine"].fillna(g["method"]).fillna("")
        g["seen"] = [("G" if zg < tg else "") + ("+" if zg < tg and zb < tm else "") + ("M" if zb < tm else "") or "—"
                     for zg, zb in zip(g["z_global"], g["z_mouth"])]
        g["out"] = [OUTCOME[(lab, z < tf)] for lab, z in zip(g["label_video"], g["z_motif"])]
        c = cal[(cal["dataset"] == ds) & (cal["poi"] == poi)].set_index("branch")
        fake = g[g["label_video"] == "fake"]
        real = g[(g["label_video"] == "real") & (g["attack"] != "rvfa")]   # rvfa excluded, as in the metrics

        cup = C[(C["dataset"] == ds) & (C["poi"] == poi)] if len(C) else pd.DataFrame()
        has_cupid = len(cup) > 0
        if has_cupid:
            n_cupid += 1
            g = g.merge(cup[["video_id", "cupid_z"]], on="video_id", how="left")
            ct = cthr.get(ds, np.nan)
            g["cout"] = [OUTCOME[(lab, z <= ct)] if pd.notna(z) and pd.notna(ct) else "—"
                         for lab, z in zip(g["label_video"], g["cupid_z"])]

        lines = [f"# {ds} {poi}", ""]
        if len(c):
            lines.append(f"- **MOTIF references:** {int(c['n_ref_videos'].iloc[0])} videos, "
                         f"{int(c['n_ref_windows'].iloc[0])} windows · leave-one-out σ global "
                         f"{sigma_note(ds, 'global', c.loc['global', 'loo_std'])}, "
                         f"mouth {sigma_note(ds, 'mouth', c.loc['mouth', 'loo_std'])}")
        lines += [f"- **MOTIF dataset EER thresholds** (z below the threshold = fake): global {tg:+.2f} · "
                  f"mouth {tm:+.2f} · fused {tf:+.2f}",
                  f"- **MOTIF outcome:** fakes caught {(fake['z_motif'] < tf).sum()}/{len(fake)} · "
                  f"genuine accepted {(real['z_motif'] >= tf).sum()}/{len(real)}"
                  + (f" · rvfa (control) accepted {(g.loc[g['attack'] == 'rvfa', 'z_motif'] >= tf).sum()}/"
                     f"{(g['attack'] == 'rvfa').sum()}" if (g["attack"] == "rvfa").any() else "")]
        if has_cupid:
            t = g[g["attack"] != "rvfa"].dropna(subset=["cupid_z"])
            y = (t["label_video"] == "fake").astype(int)
            ct = cthr.get(ds, np.nan)
            npoi = len(cwho.get(ds, []))
            lines.append(f"- **CUPID:** EER threshold {ct:+.2f}, computed on {npoi} {ds} "
                         f"{'identity' if npoi == 1 else 'identities'} ({', '.join(cwho.get(ds, []))})"
                         + (" ⚠️ single identity: optimistic threshold" if npoi == 1 else "")
                         + f" · reference σ {cup['ref_sd'].iloc[0]:.4f}")
            if y.nunique() == 2:
                lines.append(f"- **Fair comparison:** AUC MOTIF {roc_auc_score(y, -t['z_motif']):.3f} · "
                             f"CUPID {roc_auc_score(y, -t['cupid_z']):.3f}")
                if (y == 0).sum() >= 3:
                    parts = []
                    for name, col in (("MOTIF", "z_motif"), ("CUPID", "cupid_z")):
                        th = eer_threshold(y, t[col])
                        pf = t[col] <= th
                        parts.append(f"{name} {int((pf & (y == 1)).sum())}/{int(y.sum())} fakes, "
                                     f"{int((pf & (y == 0)).sum())}/{int((y == 0).sum())} false alarms")
                    lines.append("- **With the EER threshold computed on this identity** (same rule for both): "
                                 + " · ".join(parts))
        lines += ["",
                  "Sorted by MOTIF fused z (from most \"fake\" to most \"genuine\"). **Flagged by** = which MOTIF "
                  "branch alone would say fake (G global, M mouth). Video: file in this folder, if downloaded.", ""]
        head = "| Outcome | Attack | Generator | Script | global z | mouth z | fused z | Flagged by |"
        if has_cupid:
            head += " CUPID z | CUPID |"
        head += " Windows | Video |"
        lines += [head, "|" + "---|" * (head.count("|") - 1)]
        empty = "|" * (head.count("|") - 1)

        def threshold_row():
            cells = empty.split("|")
            cells[7] = f" **— threshold {tf:+.2f} —** "
            return "|".join(cells) + "|"

        above = False
        for r in g.itertuples():
            if not above and r.z_motif >= tf:
                lines.append(threshold_row())
                above = True
            row = (f"| {r.out} | {r.attack} | {r.gen} | {'' if pd.isna(r.script_type) else r.script_type} | "
                   f"{f2(r.z_global)} | {f2(r.z_mouth)} | {f2(r.z_motif)} | {r.seen} |")
            if has_cupid:
                row += f" {f2(r.cupid_z)} | {r.cout} |"
            row += (f" {'' if pd.isna(r.n_windows) else int(r.n_windows)} | "
                    f"{local.get((ds, r.video_id), '')} |")
            lines.append(row)
        if not above:
            lines.append(threshold_row())
        lines += ["", "TP = fake caught · **FN** = fake missed · TN = genuine accepted · **FP** = genuine flagged as fake. "
                  "rvfa = genuine video with cloned voice (control: MOTIF only looks at the video)."]
        if has_cupid:
            lines.append("CUPID column: outcome at CUPID's dataset EER threshold (**CUPID** line above). "
                         "Figure: `cupid_vs_motif.png`.")
        d = OUT / f"{ds}_{poi}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        old = d / "scheda.md"          # older Italian version of the sheet
        if old.exists():
            old.unlink()
        n += 1
    print(f"{n} sheets written in {OUT} (with CUPID: {n_cupid})")


if __name__ == "__main__":
    main()
