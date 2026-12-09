# Full architecture on the full manifests: results, timing, remaining errors

> **Run:** `colab/full_architecture_colab.ipynb` on Colab T4, 8/12. Stages in the order SV → anti-spoofing → CUPID → MOTIF, `CASCADE = True`. Groups of 10 POIs: download, then all four stages, then the videos are deleted (11 groups).
> **Data:** all 104 identities of the two manifests, with 10 genuine references each (1,030 references) and **2,499 test videos**.
> - **DeepSpeak:** 54 identities, 842 genuine and 1,086 fake.
> - **FakeAVCeleb:** 50 identities, 50 genuine and 521 fake (471 visual fakes plus 50 RVFA, i.e. real video with a cloned voice).
>
> Every test video was scored. All 540 DeepSpeak references and 490 FakeAVCeleb references were available. `deepspeak-v2-6.zip` did not lose any videos in this run, because each video is read individually from its zip. So no test video had to be excluded.
> **Label:** a video is fake if its video track **or** its audio track is manipulated.
> **Thresholds:** unchanged from the subset run (SV z < −3, anti-spoofing P ≥ 0.539, CUPID z < −3, MOTIF z ≤ −1.59 DS / −0.22 FAV). MOTIF's thresholds were set on the 520 subset test videos. The other **1,979 test videos (79%) are held out** from every threshold (§1.2).
> **Outputs:** `results/architecture/full_manifest_run/` contains `results.csv` (one row per test video), `summary.csv`, `stage_by_attack.csv`, `stage_cost.csv` and `timings.csv`. The per-video features are in the run's `architecture.zip`.

## 1. Results

### 1.1 Final decision

| | Fakes missed | False alarms | Balanced accuracy |
|---|---|---|---|
| DeepSpeak | 17 / 1,086 (1.6%) | 192 / 842 (22.8%) | 0.878 |
| FakeAVCeleb | 16 / 521 (3.1%) | 25 / 50 (50.0%) | 0.735 |
| **Total** | **33 / 1,607 (2.1%)** | **217 / 892 (24.3%)** | **0.868** (2,249 / 2,499 correct, 90.0%) |

The architecture **misses very few fakes**: 2% of 1,607, across every generator in both datasets. **Its weak point is false alarms**: one genuine video in four is flagged, and one in two on FakeAVCeleb.

### 1.2 Held-out videos vs the MOTIF subset

| | Subset (520 tests, MOTIF thresholds set here) | Held out (1,979 tests) |
|---|---|---|
| DeepSpeak missed / false alarms / BA | 12/245 · 13/96 · **0.908** | 5/841 · 179/746 · **0.877** |
| FakeAVCeleb missed / false alarms / BA | 3/164 · 4/15 · **0.858** | 13/357 · 21/35 · **0.682** |
| Both, BA | 0.905 | **0.864** |

- **The subset numbers were optimistic.** On the held-out videos the false-alarm rate doubles on DeepSpeak (13.5% → 24.0%) and on FakeAVCeleb (26.7% → 60.0%). Missed fakes stay rare.
- **The gap comes mostly from the thresholds, not from the detectors.** MOTIF's −0.22 threshold on FakeAVCeleb was the EER point of only 15 genuine subset videos. On the 35 held-out genuine videos it flags 16 by itself.
- The **subset part of this run reproduces the subset run exactly**: same final decision on all 520 test videos. CUPID matches to within 0.09 in z and anti-spoofing to within 0.001. SV differs only on the 12 test videos of `id00358`, whose references are not the same in the two manifests (z shifts by 0.5–1.8, no decision changes).

### 1.3 What anti-spoofing adds (3-stage vs 4-stage run)

The earlier full-manifest run without anti-spoofing (`extension_subset_run`: SV → CUPID → MOTIF, same 2,499 test videos and references) isolates the effect of the new stage:

| | 3 stages: missed / false alarms / BA | 4 stages: missed / false alarms / BA |
|---|---|---|
| DeepSpeak | 24 / 173 / **0.886** | 17 / 192 / 0.878 |
| FakeAVCeleb | 39 / 25 / 0.713 | **16** / 25 / **0.735** |
| Total | 63 / 198 / 0.869 | **33** / 217 / 0.868 |

- **On FakeAVCeleb, anti-spoofing more than halves the missed fakes (39 → 16) and adds no false alarms.** It catches 10 RVFA clips (real face, cloned voice, which the face detectors cannot see), 9 lip-sync + TTS clips and 4 face-swap + lip-sync + TTS clips.
- **On DeepSpeak it costs more than it gains.** It catches 7 more fakes, 4 of them avatar + TTS, but it adds 19 false alarms (P = 0.54–0.97). 18 of these are short read sentences, spread over 11 identities, with clusters on 489 (4), 227 (3), 334, 342 and 379 (2 each).
- Overall the two cancel out in balanced accuracy (0.869 vs 0.868). The 4-stage architecture misses half as many fakes and raises 19 more false alarms. What it buys is protection against cloned voices on a real face, which the 3-stage architecture misses by design.

### 1.4 How the cascade filters the videos

The table is cumulative, in cascade order:

| After stage | DS caught | DS false alarms | DS videos reaching it | FAV caught | FAV false alarms | FAV videos reaching it |
|---|---|---|---|---|---|---|
| 1 · SV | 221 | 39 | 1,928 (100%) | 407 | 2 | 571 (100%) |
| 2 · + anti-spoofing | 312 | 59 | 1,668 (87%) | 461 | 2 | 162 (28%) |
| 3 · + CUPID | 919 | 151 | 1,557 (81%) | 472 | 6 | 108 (19%) |
| 4 · + MOTIF | **1,069** | **192** | 858 (45%) | **505** | **25** | 93 (16%) |

AUC of each stage on the videos it scored is given below. Except for SV, these are the videos that reached the stage, not all of them, so these values are only indicative:

| | SV | Anti-spoofing | CUPID | MOTIF |
|---|---|---|---|---|
| DeepSpeak | 0.64 (all 1,928) | 0.60 (1,668) | 0.92 (1,557) | **0.98** (858) |
| FakeAVCeleb | **0.96** (561) | 0.76 (162) | 0.65 (103) | 0.68 (88) |

The pattern of the subset holds at full scale:

- **On DeepSpeak the visual stages do the work.** CUPID catches 607 fakes and MOTIF a further 150. SV alone would miss 80% of the fakes.
- **On FakeAVCeleb the audio stages do the work.** SV catches 407 of 521 fakes with 2 false alarms (SV alone: BA 0.877). After SV and anti-spoofing, only 28% of the videos reach the visual stages.

Per attack, the share of fakes caught is:

| | Attack | Caught | Main stage |
|---|---|---|---|
| DeepSpeak | avatar | 424 / 430 | CUPID 299, MOTIF 91 |
| | avatar + TTS | 125 / 128 | CUPID 71, anti-spoofing 24, SV 18 |
| | face-swap | 193 / 193 | SV 155 (the inserted face keeps the source actor's voice) |
| | lip-sync | 108 / 111 | CUPID 83, MOTIF 19 |
| | lip-sync + TTS | 219 / 224 | CUPID 121, anti-spoofing 44, MOTIF 28 |
| FakeAVCeleb | face-swap | 127 / 130 | SV 100 |
| | face-swap + lip-sync + TTS | 140 / 141 | SV 116, anti-spoofing 22 |
| | lip-sync (Wav2Lip, real audio) | **89 / 100** | SV 76 |
| | lip-sync + TTS | 100 / 100 | SV 83, anti-spoofing 15 |
| | RVFA | 49 / 50 | SV 32, anti-spoofing 16 |

## 2. Remaining errors

### 2.1 Missed fakes (33)

- **DeepSpeak, 17.**
  - **12 come from POI 229**, the same 12 as in the subset. This POI was enrolled with short, highly variable references, so its z values are compressed towards zero (§3.1 of the subset report).
  - **The other 5 are isolated.** They are 2 from POI 348 (MEMO and LivePortrait avatars), 2 from 379 (a LatentSync lip-sync and a MEMO avatar) and 1 from 489 (a LivePortrait avatar). Each sits close to a threshold: CUPID z between −2.2 and −2.9, MOTIF between −1.0 and −1.3.
  - The other 39 held-out DeepSpeak identities have no missed fake.
- **FakeAVCeleb, 16.**
  - **7 are Wav2Lip lip-syncs with the real voice**, on 7 different identities. This is the known blind spot: MOTIF z stays between −0.19 and +0.90, and the genuine audio leaves nothing for the audio stages. SV comes close on 4 of them (z −2.0 to −2.8).
  - **4 come from `id00253`, which has no reference videos in the manifest.** SV, CUPID and MOTIF cannot score it, so only anti-spoofing runs: it catches its 5 cloned-voice clips and misses its 2 face-swaps and 2 lip-syncs with real audio. The POI's genuine video passes. This is a gap in the data, not a detector failure.
  - **4 are from `id03781`.** Every stage scores them close to the genuine video (all z between −0.3 and +0.3). The same POI is also missed in the RTC run.
  - The last missed fake is an RVFA clip (P = 0.49, just under 0.539).

### 2.2 False alarms (217)

| Flagged by | DeepSpeak | FakeAVCeleb |
|---|---|---|
| SV | 39 | 2 |
| Anti-spoofing | 20 | 0 |
| CUPID | **92** | 4 |
| MOTIF | 41 | **19** |
| **Total** | **192 / 842** | **25 / 50** |

**On DeepSpeak, CUPID is the main source of false alarms, and spontaneous speech is the main cause.**

| DeepSpeak genuine videos | Flagged | Rate |
|---|---|---|
| Short read sentences | 85 / 565 | 15% |
| Long read passages | 18 / 79 | 23% |
| **Unscripted** | **89 / 198** | **45%** |

- 61 of CUPID's 92 false alarms are on unscripted videos, and so are 26 of MOTIF's 41.
- The references are short read sentences. When the user speaks freely, the face's expression and head motion move away from the enrollment, and the reference-calibrated face stages treat that as an impostor.
- Unscripted speech is 23% of the genuine DeepSpeak test videos but 46% of their false alarms.
- **The audio stages fail on short read sentences instead.** 38 of SV's 39 and 18 of anti-spoofing's 20 false alarms are on short read sentences: a few seconds of audio give a noisier embedding.

**The false alarms are spread over many identities.** 73 of the 104 POIs have at least one false alarm, and 31 have three or more. Seven DeepSpeak POIs have 8 or more of their 16 genuine videos flagged: 227, 290, 307, 334, 382, 414 (9) and 415. So there is no single bad identity, as POI 229 was for the misses.

**On FakeAVCeleb the cause is MOTIF's threshold.** 19 of the 25 false alarms come from MOTIF, at z between −0.32 and −2.36 against −0.22. Of the remaining six, 4 come from CUPID (one at z −22.5 on `id03897`) and 2 from SV (`id01192`, `id01544`, a session mismatch with the VoxCeleb2 references). Each FakeAVCeleb POI has a single genuine video recorded in a different session from its references, so this dataset measures cross-session drift. With 50 genuine videos, 50% has a 95% interval of about 36–64%.

### 2.3 What this means for the design

- **The thresholds have to be calibrated on held-out data, not on the subset.** At full scale the subset thresholds give 24% false alarms against 15% on the subset.
- **Enrollment needs spontaneous speech.** Almost half of the unscripted genuine videos are flagged. References that include free speech are the most direct way to reduce false alarms on DeepSpeak.
- **On FakeAVCeleb, MOTIF should be stricter or skipped.** Its −0.22 threshold buys 33 caught fakes (the ones that reach it) at the price of 19 of the 25 false alarms.

## 3. Timing

### 3.1 This run

| | |
|---|---|
| Wall-clock time, cascade (11 groups) | **1.47 h** |
| Features computed in this run | anti-spoofing on 1,830 videos; SV on 253; CUPID on 28; MOTIF on 44 (35 tests, 9 references) |
| Features reused | CUPID, MOTIF and SV features of the earlier full-manifest runs (`architecture_cache_full.zip`, 8,016 files) |

Most of the 1.47 h is therefore downloading the 3,529 videos, which is about 7 min per group of 10 POIs. Anti-spoofing, the only stage computed from scratch, took 75 s in total.

### 3.2 Projected cost without cached features

This projection uses the median per video measured in the earlier full-manifest runs: SV 0.03 s, anti-spoofing 0.03 s, CUPID 0.70 s per test and 0.52 s per reference, MOTIF 5.4 s per test and 4.7 s per reference. References are counted once per POI that still has videos at that stage.

| Stage | Videos, cascade (tests) | Cascade | Every stage on every video |
|---|---|---|---|
| SV | 2,489 | 2 min | 2 min |
| Anti-spoofing | 1,830 | 1 min | 1.3 min |
| CUPID | 1,660 | 28 min | 38 min |
| MOTIF | 946 | **163 min** | **307 min** |
| **Total, stages** | | **≈ 3.2 h** | **≈ 5.8 h** |

- **The cascade saves about 45% of the compute**, because only 45% of DeepSpeak and 16% of FakeAVCeleb test videos reach MOTIF.
- MOTIF is still 85% of the cost. It is about 150× slower than either audio stage and about 8× slower than CUPID.
- The earlier 3-stage run computed MOTIF for real on 2,009 videos (1,038 tests, 971 references) and needed **4.1 h for MOTIF alone**. This matches the projection.
- Adding anti-spoofing costs 1 min and removes 165 videos from the expensive stages. Running it as the second stage therefore pays for itself.

## 4. Summary

On all 104 identities and 2,499 test videos, the four-stage cascade **misses 2% of the fakes** (33 / 1,607) but **flags 24% of the genuine videos**, for a balanced accuracy of **0.878 on DeepSpeak and 0.735 on FakeAVCeleb** (0.868 overall).

- **On the 79% of the data that did not set any threshold**, balanced accuracy is 0.864. This is the number to report.
- **The missed fakes are concentrated:**
  - one badly enrolled DeepSpeak identity (POI 229, 12 of 17);
  - Wav2Lip lip-syncs with real audio on FakeAVCeleb (7 of 16);
  - two FakeAVCeleb identities: `id00253`, which has no references, and `id03781`, which no stage separates from its genuine video (4 each).
- **The false alarms are spread out and have two causes:**
  - unscripted speech against read-sentence references, which drives CUPID on DeepSpeak (45% of unscripted genuine videos are flagged);
  - MOTIF's tight threshold against cross-session references on FakeAVCeleb.
- **Anti-spoofing more than halves the missed FakeAVCeleb fakes (39 → 16) at no false-alarm cost there,** but adds 19 false alarms on DeepSpeak.
- **The cascade runs the whole evaluation in about 3.2 h of compute on a T4,** against 5.8 h for every stage on every video.
