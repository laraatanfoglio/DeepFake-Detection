# MOTIF failure analysis: results and report text

> **Data:** Colab run of 3/12 (`results/motif_failure/`). **520 test videos**: DeepSpeak 12 identities (96 genuine, 245 fake), FakeAVCeleb 15 identities (15 genuine, 149 fake, 15 rvfa controls). 5 videos could not be processed (decoder crash), 1 FakeAVCeleb identity skipped (fewer than 2 valid references).
> **Report figures:** `results/motif_failure/report_fig1_global_vs_mouth.png`, `report_fig2_errors.png` (regenerate with `make_report_figures.py`).
> **Space:** ~1 page (text + Table 1 + Figures 1–2). Everything else goes to the appendix or to the 16/12 slides.

---

## 0. Key findings (for the group)

| # | Finding | Quick-test hypothesis |
|---|---|---|
| 1 | **Large gap between datasets:** fused AUC 0.981 [0.967–0.992] on DeepSpeak, 0.796 [0.653–0.910] on FakeAVCeleb | — |
| 2 | **FakeAVCeleb lip-sync (Wav2Lip) is the blind spot:** AUC 0.62 / 0.69, 50–60% of fakes missed; 33 of the 39 FakeAVCeleb false negatives are Wav2Lip | ✅ confirmed |
| 3 | **False alarms = spontaneous speech:** on DeepSpeak *all* false positives are `unscripted` videos (25% of them), 0% on read sentences; 89% of the references are short read sentences | new |
| 4 | **Same-session references ⇒ calibration "too tight":** leave-one-out σ of the global branch ~0.002 on DeepSpeak vs ~0.05 on FakeAVCeleb ⇒ huge z-scores (down to −440) and high AUC. The DeepSpeak result is optimistic | ⚠️ partly: σ does not explain errors **per identity** (ρ ≈ 0) |
| 5 | **Complementary branches, but the global one dominates the fusion:** on DeepSpeak \|z_global\| ≈ 4× \|z_mouth\|; averaging the z-scores still gives the best AUC on both datasets | ✅ |
| 6 | **The mouth branch helps where it should:** on FakeAVCeleb 33% of lip-syncs are caught *only* by the mouth branch | ✅ |
| 7 | **Max aggregation is NOT the main problem:** max gives the best AUC (DS global 0.978 vs 0.926 mean and 0.875 worst window); only 33% of FNs have a majority of "fake" windows | ❌ rejected (was 56% in the quick test) |
| 8 | **Head pose:** weak effect on fakes; on FakeAVCeleb **genuine** videos a turned head lowers z (ρ ≈ −0.5/−0.6) ⇒ false alarms | ⚠️ weaker than expected |
| 9 | **fps, duration, padded windows, missed face detection:** no systematic effect (face always detected, `valid_ratio` = 1) | ❌ rejected |
| 10 | **rvfa control:** z 0.36 ≈ genuine 0.31 ⇒ MOTIF correctly ignores audio | ✅ sanity check |
| 11 | **Thresholds do not transfer:** EER threshold −1.59 (DeepSpeak) vs −0.22 (FakeAVCeleb) | ✅ (values differ from the quick test) |

---

## 1. Protocol (text)

> We analyse MOTIF's errors on 520 test videos: 341 from 12 DeepSpeak v2 test identities (96 genuine, 245 fake) and 164 from 15 FakeAVCeleb identities (15 genuine, 149 fake), plus 15 real-video/cloned-voice clips used as a control. Each identity is enrolled with 10 genuine references (VoxCeleb2 for FakeAVCeleb), scores are calibrated with MOTIF's per-identity leave-one-out z-score, and, for face-swaps, the person of interest is the identity whose face is inserted. Fakes generated from a reference recording are excluded. Errors are counted at the dataset-level EER threshold, using the visual label.

---

## 2. Table 1: AUC and missed fakes per attack

| Dataset · attack | n | Fused AUC [95% CI] | Missed: global / mouth / fused |
|---|---|---|---|
| DS · face-swap | 37 | 0.999 [0.997–1.000] | 0% / 0% / 0% |
| DS · avatar | 100 | 0.986 [0.968–0.997] | 5% / 16% / 4% |
| DS · avatar + cloned voice | 33 | 0.980 [0.954–0.998] | 6% / 6% / 6% |
| DS · lip-sync | 25 | 0.961 [0.919–0.991] | 20% / 20% / 12% |
| DS · lip-sync + cloned voice | 50 | 0.968 [0.941–0.990] | 14% / 24% / 12% |
| FAV · face-swap | 44 | 0.892 [0.764–0.982] | 7% / 11% / 7% |
| FAV · face-swap + lip-sync + voice | 45 | 0.893 [0.763–0.984] | 2% / 22% / 7% |
| FAV · lip-sync | 30 | **0.618** [0.427–0.791] | **67% / 40% / 60%** |
| FAV · lip-sync + cloned voice | 30 | **0.687** [0.484–0.862] | **57% / 43% / 50%** |
| **Genuine flagged as fake** | DS 96 / FAV 15 | — | DS 6% · FAV 27% |

---

## 3. Results text (~3 paragraphs)

**Which attacks escape.**
> MOTIF is near-perfect on face-swaps (AUC 0.999 on DeepSpeak) and strong on DeepSpeak avatars and lip-syncs (AUC ≥ 0.96), but it largely fails on FakeAVCeleb lip-sync: Wav2Lip videos reach AUC 0.62–0.69 and 50–60% of them are accepted as genuine; they account for 33 of the 39 missed FakeAVCeleb fakes. These are frontal, low-resolution clips where only the mouth region is resynthesised, so head pose and global facial dynamics remain those of the real person (Fig. 1, upper-right cluster). On DeepSpeak, LatentSync is the hardest generator (15% missed).

**Branches and fusion.**
> The two branches are complementary (Fig. 1). On DeepSpeak, 84% of the fakes are caught by both branches, 9% only by the global branch and 2% only by the mouth branch; on FakeAVCeleb the mouth branch is the only one to catch 33% of the lip-syncs. Averaging the calibrated z-scores always beats the single branches (AUC 0.981 vs 0.978/0.954 on DeepSpeak, 0.796 vs 0.760/0.751 on FakeAVCeleb), but the fusion is unbalanced: on DeepSpeak the global z-scores are about four times larger in magnitude than the mouth ones, so the global branch dominates the average.

**Why it fails.**
> Three causes emerge. *(i) Reference–test mismatch in speaking style:* all DeepSpeak false alarms are spontaneous (unscripted) recordings — 25% of them are flagged as fake, against 0% of the read sentences — while 89% of the references are short read sentences (Fig. 2b). *(ii) Reference homogeneity:* DeepSpeak references come from a single recording session, so the leave-one-out spread of the global branch collapses (σ ≈ 0.002 vs 0.05 on FakeAVCeleb with VoxCeleb2 references) and any deviation yields extreme z-scores (down to −440); this makes DeepSpeak results optimistic and thresholds non-transferable (EER threshold −1.6 vs −0.2). *(iii) Head pose on genuine videos:* on FakeAVCeleb, turned heads lower the score of genuine videos (Spearman ρ ≈ −0.5). By contrast, MOTIF's max-similarity aggregation is not the main culprit: it gives the best AUC (0.978 vs 0.926 for window averaging), and only a third of the missed fakes have a majority of suspicious windows. Frame rate, clip length and face-detection failures show no systematic effect.

**Limitations (1–2 lines):**
> The sample is small (27 identities, one genuine test video per FakeAVCeleb identity), thresholds are set on the test data (analysis, not evaluation), and FakeAVCeleb references come from an unofficial VoxCeleb2 mirror.

---

## 4. Figures (captions)

- **Figure 1** (`report_fig1_global_vs_mouth.png`): *Calibrated z-scores of the global (3DMM) and mouth branches, symlog scale; dashed lines are the dataset-level EER thresholds. Lower-left: caught by both branches. FakeAVCeleb lip-syncs (red) concentrate near the genuine videos (blue).*
- **Figure 2** (`report_fig2_errors.png`): *(a) Fraction of fakes accepted as genuine, per attack and branch. (b) False alarms on DeepSpeak genuine videos by speaking style; references are 89% short read sentences.*
- **Appendix / slides:** `fig_FN_gallery.png` (worst FNs: all FakeAVCeleb Wav2Lip, frontal face, artefacts only around the mouth; identity id00374 appears 3 times) and `fig_FP_gallery.png` (flagged genuine videos: upward gaze or turned head, marked expressions, spontaneous speech).

---

## 5. RTC: the same clips after a video call (Kaggle run of 4/12)

> **Data:** `results/motif_failure/rtc/` (`rtc_scores_motif.csv`, analysed with `analyze_rtc.py` → `rtc_auc.csv`, `rtc_errors.csv`, `rtc_shift.csv`, `rtc_stats_corr.csv`, `report_fig3_rtc.png`). DeepSpeak: 56 clips (16 genuine, 40 fake); FakeAVCeleb: 48 clips (8 genuine, 32 fake, 8 rvfa excluded). 398 scores over 4 conditions; the clips of recording `fakeavceleb-meet(2)` are missing (split failed), plus a few decoder crashes. Threshold = EER of the Colab run on clean data.

| Dataset | Condition | Fused AUC | Genuine flagged as fake | Fakes caught |
|---|---|---|---|---|
| DeepSpeak | original | 0.992 | 6% | 100% |
| | Meet | 0.848 | **88%** | 100% |
| | Teams | 0.790 | **93%** | 100% |
| | Zoom | 0.721 | **100%** | 100% |
| FakeAVCeleb | original | 0.664 | 50% | 72% |
| | Meet | 0.593 | 86% | 77% |
| | Teams | 0.683 | 57% | 84% |
| | Zoom | 0.629 | 71% | 81% |

**Findings:**
1. **On DeepSpeak the call turns almost every genuine video into a "fake".** The median z of genuine videos goes from +0.4 to −6/−10 (global branch −11/−19); at the clean-data threshold 88–100% of genuine videos become false alarms. Ranking also degrades (AUC 0.99 → 0.85 Meet, 0.79 Teams, 0.72 Zoom).
2. **Same cause (ii) as in Section 3:** DeepSpeak references come from a single clean session, so σ is tiny and any domain shift (compression, rescaling) produces huge z-scores. Genuine videos shift more than fakes (−6.7 vs −3.1 on Meet) because they start close to the references.
3. **FakeAVCeleb is almost unaffected:** shifts of −0.1/−0.5 and AUC unchanged within the CI. VoxCeleb2 references are already compressed, varied YouTube videos, so σ is wider and the call changes little. Even Teams at ~180p and 64 kbps does not lower the AUC.
4. **WebRTC statistics:** on FakeAVCeleb z drops more with low resolution, low fps and resolution changes (Spearman ρ ≈ 0.3, p ≈ 0.01); on DeepSpeak there is no correlation (ρ ≈ 0.1): the shift is always there, even at 720p and 2 Mbit/s, so it depends on going through the call at all, not on network quality.
5. **Branches:** the global (3DMM) branch is the most sensitive to the call; the mouth branch shifts less (−2/−3 on DeepSpeak genuine videos).

**Text:**
> **Robustness to video-conferencing.** We replayed 104 test clips through Google Meet, Microsoft Teams and Zoom and scored the received streams against the same clean references. On DeepSpeak, the call alone shifts genuine videos far below the threshold (median z from +0.4 to between −6 and −10), so 88–100% of genuine clips are flagged at the clean-data threshold and the AUC drops from 0.99 to 0.85 (Meet), 0.79 (Teams) and 0.72 (Zoom). The shift does not correlate with bitrate or resolution (|ρ| ≈ 0.1): it is a domain gap between clean, single-session references and any transmitted video, amplified by their tiny leave-one-out spread. FakeAVCeleb, whose VoxCeleb2 references are already heterogeneous, compressed web videos, is almost unaffected (AUC 0.66 → 0.59–0.68, shifts below 0.5), and only degrades with low resolution and frame rate (ρ ≈ 0.3). Enrolling references under realistic conditions, or recalibrating per platform, is therefore necessary before deployment.

**Figure 3 caption** (`rtc/report_fig3_rtc.png`): *Fused MOTIF z-scores of the same clips before (original) and after a Meet, Teams or Zoom call (symlog scale; dashed line: EER threshold on clean data), and AUC with 95% bootstrap CI.*

**Limitations to state:** the "after the call" condition also includes the receiver-side OBS recording (~1 Mbit/s, 1280×720), which cannot be separated from the platform; no WebRTC statistics for Zoom (web client); few genuine clips (16 + 8), hence wide CIs, especially on FakeAVCeleb.

---

## 6. CUPID on the identities where MOTIF fails (preliminary, 4 identities)

> **Data:** `results/motif_failure/cupid/` (Kaggle notebook `kaggle/cupid_check_poi.ipynb`, imported with `import_cupid.py`). Same 10 references and same test videos as MOTIF; CUPID scores are calibrated with the same leave-one-out z-score. Identities: DeepSpeak 227 (control, MOTIF works) and 229 (13 of the 15 DeepSpeak FNs), FakeAVCeleb id00495 and id00374 (many Wav2Lip FNs).

| Identity | Genuine / fake | AUC MOTIF | AUC CUPID | Spearman ρ (MOTIF vs CUPID z) |
|---|---|---|---|---|
| DeepSpeak 227 | 8 / 28 | 0.946 | 0.906 | 0.89 |
| DeepSpeak 229 | 8 / 19 | 0.868 | 0.855 | 0.68 |
| FakeAVCeleb id00374 | 1 / 8 | 1.000 | 0.500 | 0.82 |
| FakeAVCeleb id00495 | 1 / 12 | 0.750 | 0.667 | 0.57 |

**Findings so far:**
1. **MOTIF ranks at least as well as CUPID on all 4 identities**, and the two detectors are strongly correlated: on DeepSpeak they fail on the same videos.
2. **CUPID does not cover MOTIF's blind spot:** for CUPID all 8 FakeAVCeleb Wav2Lip videos look *more* genuine than the genuine video. Wav2Lip only resynthesises the low-resolution mouth, so face appearance is unchanged too.
3. **Where CUPID helps is calibration, not ranking:** on id00495 MOTIF misses 4 face-swaps at the dataset threshold that CUPID places clearly below the genuine video.
4. **Identity 229 is hard for both methods:** its references are the least self-consistent for MOTIF (global σ 0.020 vs ≤0.007) *and* for CUPID (σ 0.038 vs 0.001 for 227). The problem lies in the reference set, not in the type of cue.
5. **Shared false alarms:** the two genuine unscripted videos of 227 that MOTIF flags are also the most suspicious for CUPID ⇒ the speaking-style mismatch (cause (i)) affects CUPID too.

**Efficiency-oriented cascade (proposal, simulated on the same 85 videos):** CUPID (15 frames, fast) first; if `cupid_z < −3` the video is flagged as fake, otherwise MOTIF (all frames, slower, also sees lip-sync) decides. Same accuracy as MOTIF alone (24/67 fakes missed, 2/18 false alarms) while MOTIF runs on only ~60% of the videos; with `cupid_z < −2`, 3 more fakes are caught at no extra false alarms. Caveats: a genuine unscripted video reaches CUPID z −24.5 (so "certainly fake" is not safe), savings vary a lot across identities, thresholds are chosen on the same videos, and the time savings still have to be measured.

**Limitations:** 4 identities only; one genuine video per FakeAVCeleb identity, so the FakeAVCeleb AUCs are very noisy. The group's CUPID evaluation files (`CUPID_project/eval_results/*.json`) are empty (0 subjects), so these are the first CUPID numbers on our data.

---

## 7. To do
- [x] **RTC (D7):** done, see Section 5. Proposal: in the report replace Fig. 2b with Fig. 3 (or move it to the appendix).
- [ ] **Link with the group's fusion:** the different z scale across branches (finding 5) applies to CUPID too: an equal-weight fusion of z-scores will be dominated by the branch with the smallest σ. Proposal: normalise z per branch (e.g. divide by the std of z on validation genuine videos) or use ranks.
- [ ] **Mitigation to propose** (discussion / future work): more varied references (spontaneous speech, different sessions) against false alarms; a local mouth-artefact detector for low-resolution lip-sync (where MOTIF sees no motion difference). Planned test: re-enrol DeepSpeak identities with some unscripted references from the cached MOTIF embeddings.
- [ ] Cascade vs fusion: see `cascade_motif_fallback.md`.
- [ ] CUPID on more identities (id00186 next) to confirm Section 6.
- [ ] Check the 3DMM angle order ([pitch, yaw, roll]) before quoting the head-pose result.
