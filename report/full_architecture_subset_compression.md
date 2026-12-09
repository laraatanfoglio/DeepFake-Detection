# Full architecture on the MOTIF subset under offline H.264 compression

> **Run:** `colab/full_architecture_colab.ipynb` on Colab T4, 8/12. `DATASET = "motif_subset"`, `COMPRESS = [23, 40]`. Stages in the order SV → anti-spoofing → CUPID → MOTIF, with `CASCADE = True`. 3 groups of 10 POIs, 0.99 h.
> **Data:** the 520 test videos of the subset, the same as in `full_architecture_subset.md`. DeepSpeak has 12 identities (96 genuine, 245 fake) and FakeAVCeleb has 15 identities (15 genuine, 164 fake). Each test video is scored three times:
> - **clean**: the original file;
> - **CRF 23**: mild H.264 re-encoding;
> - **CRF 40**: heavy H.264 re-encoding, about 27 kbps on a sample clip against 300 kbps at CRF 23.
>
> Compression keeps the resolution and frame rate, and **copies the audio unchanged**. The **references stay clean**, as they would be if a user enrolled from good recordings and was then seen through a degraded stream.
> **Compression:** done offline, outside Colab, with `colab/compress_subset_local.py`. It uses the same ffmpeg command as the notebook (`libx264 -preset medium -crf q -pix_fmt yuv420p -c:a copy`, ffmpeg 9.1) and produced all 1,040 files (520 × 2). On Colab and Kaggle the encoding step itself had killed the session. The notebook takes the files from `architecture_compressed_subset.zip` and never runs ffmpeg.
> **Thresholds:** unchanged (SV z < −3, anti-spoofing P ≥ 0.539, CUPID z < −3, MOTIF z ≤ −1.59 DS / −0.22 FAV).
> **Outputs:** `results/architecture/subset_compression_run/` contains `results.csv` (one row per test video and condition, column `condition`), `summary.csv`, `stage_by_attack.csv`, `stage_cost.csv` and `timings.csv`.

## 1. Final decision

| | Condition | Fakes missed | False alarms | BA |
|---|---|---|---|---|
| DeepSpeak | clean | 12 / 245 | 13 / 96 | **0.908** |
| | CRF 23 | 12 / 245 | 35 / 96 | 0.793 |
| | CRF 40 | 5 / 245 | **86 / 96** | 0.542 |
| FakeAVCeleb | clean | 3 / 164 | 4 / 15 | **0.858** |
| | CRF 23 | 3 / 164 | 5 / 15 | 0.824 |
| | CRF 40 | 1 / 164 | 8 / 15 | 0.730 |
| **Both** | clean | 15 / 409 | 17 / 111 | **0.905** (488 / 520 correct) |
| | CRF 23 | 15 / 409 | 40 / 111 | 0.801 (465 / 520) |
| | CRF 40 | 6 / 409 | 94 / 111 | 0.569 (420 / 520) |

- **The clean condition reproduces the subset run exactly.** The final decision is the same on all 520 videos. The CUPID, SV and anti-spoofing scores are identical, and MOTIF differs by at most 0.76 in z on 5 of 159 clips, with no decision changes. So the three conditions can be compared clip by clip.
- **Compression never hides a fake.** Missed fakes stay the same at CRF 23 and drop at CRF 40 (15 → 6). The cost is entirely on the genuine side: false alarms go from 17 to 40 at CRF 23 and to 94 of 111 at CRF 40.
- **At CRF 40 the architecture flags almost everything on DeepSpeak** (86 of 96 genuine videos). This is the same failure seen after real calls with clean references in the RTC run.

## 2. Which stage breaks

**The audio stages are unaffected.** The audio track is copied, so the SV and anti-spoofing scores are identical in all three conditions (difference 0). As a consequence, exactly the same videos reach CUPID in every condition: 261 DeepSpeak and 30 FakeAVCeleb. **This makes CUPID's numbers directly comparable across conditions.** MOTIF only sees what CUPID lets through, and that changes with compression.

| | Condition | CUPID AUC (genuine median z) | CUPID flags, genuine | MOTIF flags, genuine (of those reaching it) |
|---|---|---|---|---|
| DeepSpeak | clean | 0.925 (+0.01) | 8 / 92 | 1 / 84 |
| | CRF 23 | 0.880 (−0.41) | 12 / 92 | **19 / 80** |
| | CRF 40 | 0.669 (**−5.89**) | **69 / 92** | 13 / 23 |
| FakeAVCeleb | clean | 0.747 (−0.33) | 1 / 15 | 3 / 14 |
| | CRF 23 | 0.729 (−0.28) | 1 / 15 | 4 / 14 |
| | CRF 40 | 0.747 (−0.21) | 1 / 15 | 7 / 14 |

Per-clip shift against the clean file on DeepSpeak (median, genuine and fake together):

- **CUPID:** −0.25 at CRF 23, −3.97 at CRF 40;
- **MOTIF:** −0.52 at CRF 23 (119 clips), −1.28 at CRF 40 (only 49 clips reach it).

The two face stages react differently:

- **At CRF 23, MOTIF breaks first.**
  - The 23 new DeepSpeak false alarms come 17 from MOTIF and 6 from CUPID.
  - MOTIF's threshold on DeepSpeak (−1.59) is tight, and mild compression moves genuine clips by about half a z unit, which is enough to push many across it.
  - **The new false alarms cluster on two identities.** On POI 285, MOTIF z drops from between −0.2 and +1.2 to between −6 and −10 on 6 clips, and all 8 of its genuine videos are flagged, against 1 when clean. POI 290 also goes from 4/8 to 8/8, with CUPID reaching z = −23.5 on one clip.
  - The other 10 POIs gain 0–4 false alarms each. So at mild compression the damage depends strongly on the identity.
- **At CRF 40, CUPID breaks.** Genuine clips drift to z ≈ −6 and CUPID alone flags 69 of 92. Ten of the 12 DeepSpeak POIs then have all 8 genuine videos flagged. The two exceptions are 229 and 254 (3/8 each); POI 229 has the widest reference spread, which absorbs the drift.
- **FakeAVCeleb is almost insensitive.** The sources are already 224×224 and compressed, and CUPID's AUC does not move (0.73–0.75). Only MOTIF's −0.22 threshold, already the cause of the clean false alarms, picks up the small extra shift: it flags 3 → 4 → 7 of 14 genuine videos.
- **The fakes caught "for free" at CRF 40 are not a gain.** 8 DeepSpeak and 3 FakeAVCeleb fakes become caught because everything drifts towards "fake", not because the detectors see the manipulation better. One fake per dataset is even lost.

## 3. Comparison with the RTC compression test

The RTC compression run applied the same encoding to the 104 clean RTC test clips. Both tests agree:

| | Subset (this run) | RTC clips |
|---|---|---|
| DeepSpeak false alarms, clean → CRF 23 → CRF 40 | 13 → 35 → 86 of 96 | 3 → 6 → 16 of 16 |
| DeepSpeak genuine median z at CRF 40, CUPID | −5.9 | −5.4 |
| BA both datasets, clean → CRF 23 → CRF 40 | 0.905 → 0.801 → 0.569 | 0.842 → 0.779 → 0.571 |
| BA after real calls, clean references | — | 0.535–0.571 |

- **CRF 40 reproduces what a real call does to the face stages.** It gives the same balanced accuracy (0.57) as Meet, Teams and Zoom with clean references, on both test sets.
- **CRF 23 already costs about 10 points of balanced accuracy on the subset**, a bit more than on the RTC clips (6 points). The subset has 6 times as many genuine DeepSpeak clips, and includes identities like POI 285 and 290 that react strongly to a mild drift.

## 4. Timing

| | |
|---|---|
| Offline compression (local PC, 1,040 encodes) | Encoding about 0.5 s per clip. The script's wall-clock time is set by downloading the 520 originals from Hugging Face. Output: 441 MB. |
| Colab run, 3 groups | **0.99 h**: about 7 min of download per group, the rest is stage computation |
| Features of the clean videos and references | Reused from the earlier subset features (cache on Drive). Only 10 CUPID, 11 MOTIF and 109 SV clean features were recomputed. |

Stage cost measured in this run, compressed videos only (median per video, total):

| Stage | CRF 23 | CRF 40 | Total in the run |
|---|---|---|---|
| SV | 520 × 0.04 s | 520 × 0.04 s | 50 s (1,149 videos) |
| Anti-spoofing | 332 × 0.03 s | 332 × 0.03 s | 37 s (996 videos) |
| CUPID | 291 × 0.75 s | 291 × 0.67 s | 8.3 min (592 videos) |
| MOTIF | 148 × 4.9 s | 76 × 4.6 s | 31.8 min (236 videos) |

- **Compression does not change the cost per video.** The medians match the clean subset run (CUPID 0.7 s, MOTIF 4.5–5 s).
- **At CRF 40 the cascade gets cheaper** (76 videos reach MOTIF instead of 148), but only because CUPID now flags most genuine videos.

## 5. Takeaways

- **The architecture's weakness under compression is on genuine users, not on fakes.** Missed fakes never increase. False alarms rise from 15% to 36% at CRF 23 and to 85% at CRF 40.
- **The audio branch is immune to video compression**, and on FakeAVCeleb it keeps the result stable. On DeepSpeak, which depends on the face stages, compression is the main risk.
- **Mild compression hits MOTIF and specific identities; heavy compression hits CUPID and everyone.**
- **The fix is the same as for calls:** enroll the references through the same channel and quality as the test, or re-calibrate the thresholds per quality level. With clean references, a starved stream (CRF 40, about 30 kbps) makes the face stages unusable, exactly as Meet, Teams and Zoom did.

**Limitations.** Only 15 genuine FakeAVCeleb clips, and 8 genuine clips per DeepSpeak identity. Compression is offline H.264 at fixed CRF; real streams vary the bitrate over time and also drop frames and rescale. The MOTIF thresholds were set on these same clean videos, so the clean condition is optimistic. The degradation from clean to compressed is not affected by that.
