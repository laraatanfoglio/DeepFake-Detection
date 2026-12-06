# Full architecture on the MOTIF subset: results, timing, remaining errors

> **Run:** `kaggle/full_architecture.ipynb`, Kaggle T4, end to end on raw videos (download, all four detectors, decision), 6/12.
> **Data:** the 789 videos of the MOTIF failure-analysis subset, i.e. 27 identities with 10 genuine references each and **520 test videos**:
> - DeepSpeak: 12 identities, 96 genuine, 245 fake;
> - FakeAVCeleb: 15 identities, 15 genuine, 164 fake (149 visual fakes + 15 RVFA, real video with a cloned voice).
>
> **Label:** a video is fake if its video **or** its audio is fake.
> **Outputs:** `results/architecture/subset_run/`, with a per-video `results.csv`, `summary.csv`, `stage_by_attack.csv`, `stage_cost.csv` and `timings.csv`.

## 1. The architecture

The four detectors run as an **OR cascade**: a video is declared fake as soon as one stage flags it, and the remaining stages are skipped for that video. The order does not change any decision, only the cost (§4). The run used the cheapest order:

| # | Stage | Cue | Fake if | Threshold set on |
|---|---|---|---|---|
| 1 | **Speaker verification** (WavLM-Base+ SV, frozen) | is it the POI's voice? | LOO z < −3 vs the POI's references | fixed a priori |
| 2 | **Anti-spoofing** (WavLM-Base+ + LoRA, trained on ASVspoof 5 + In-the-Wild) | is the voice synthetic? | P(fake) ≥ 0.539 | EER on its own validation set (no test data) |
| 3 | **CUPID** (frozen) | face appearance | LOO z < −3 | fixed a priori |
| 4 | **MOTIF** (frozen, global + mouth branch) | face and lip motion | z ≤ −1.59 (DS), −0.22 (FAV) | dataset EER **on these test videos** (optimistic) |

All four models are frozen or trained only on external data: nothing is fitted on DeepSpeak or FakeAVCeleb. The only exception is MOTIF's thresholds, which come from the failure analysis on this same subset. The full-manifest run (3,529 videos) removes this bias for about 78% of the videos.

## 2. Results

### 2.1 Final decision

| | Fakes missed | False alarms | Balanced accuracy |
|---|---|---|---|
| DeepSpeak | 12 / 245 (4.9%) | 13 / 96 (13.5%) | 0.908 |
| FakeAVCeleb | 3 / 164 (1.8%) | 4 / 15 (26.7%) | 0.858 |
| **Total** | **15 / 409** | **17 / 111** | **488 / 520 correct (93.8%)** |

**Consistency check.** The end-to-end run reproduces the scores of the separate per-branch runs on every video:
- **CUPID and SV:** identical (maximum difference < 10⁻⁴).
- **MOTIF:** correlation 0.9998. 19 of 159 videos move by up to 0.75 in z, and none crosses the threshold.
- **Anti-spoofing:** identical on most clips, but 9 clips change decision. The separate evaluation scored clips in batches, padding short clips with zeros without a mask. The architecture scores each clip on its own, as in training, and gives much lower P(fake) on those 9. The detection AUC is unchanged (0.79 on DeepSpeak, 1.00 on FakeAVCeleb).

**Net effect:** one fewer false alarm than the result reconstructed from the separate runs (487 → 488 correct).

### 2.2 Each branch alone vs the architecture

**Each branch alone.** Scores from the separate per-branch runs, every test video scored, same thresholds as the architecture. AUC against the final label; in brackets, against the branch's own modality (video label for CUPID/MOTIF, audio label for anti-spoofing).

| Branch | AUC DS | AUC FAV | Caught DS | Caught FAV | False alarms DS | False alarms FAV |
|---|---|---|---|---|---|---|
| CUPID | 0.929 | 0.714 (0.738) | 179 / 245 | 37 / 164 | 8 / 96 | 1 / 15 |
| MOTIF | **0.981** | 0.770 (0.794) | **230 / 245** | 115 / 164 | 6 / 96 | 4 / 15 |
| Speaker verification | 0.655 | **0.987** | 48 / 245 | **138 / 164** | 2 / 96 | 0 / 15 |
| Anti-spoofing | 0.595 (0.780) | 0.793 (0.999) | 44 / 245 | 77 / 164 | 3 / 96 | 0 / 15 |

**Cumulative, in the order of the cascade** (architecture run):

| After stage | DS caught | DS false alarms | DS videos reaching it | FAV caught | FAV false alarms | FAV videos reaching it |
|---|---|---|---|---|---|---|
| 1 · SV | 48 | 2 | 341 (100%) | 138 | 0 | 179 (100%) |
| 2 · + anti-spoofing | 76 | 4 | 291 (85%) | 149 | 0 | 41 (23%) |
| 3 · + CUPID | 196 | 12 | 261 (77%) | 151 | 1 | 30 (17%) |
| 4 · + MOTIF | **233** | **13** | 132 (39%) | **161** | **4** | 27 (15%) |

**Reading:**
- **The two datasets need different branches.**
  - On **DeepSpeak** the visual branches do almost all the work. MOTIF alone catches 230/245. The audio branches are weak because most DeepSpeak fakes keep the POI's real voice, or clone it well.
  - On **FakeAVCeleb** it is the opposite. Speaker verification alone catches 138/164 with no false alarms, because face-swaps and lip-syncs carry another person's voice. MOTIF is weak on low-resolution Wav2Lip.
  - **No single branch works on both datasets; the architecture does** (BA 0.908 / 0.858).
- **Where the architecture gains:** on FakeAVCeleb, BA goes from 0.717 (MOTIF alone) to 0.858, and missed fakes drop from 49 to 3. It also covers attacks that the visual branches cannot see by construction: in the earlier voice-swap test (real POI video + another person's real voice), SV caught 172/192 swaps on DeepSpeak and 28/30 on FakeAVCeleb.
- **Where it loses:** on DeepSpeak alone, MOTIF has a higher BA (0.938) than the architecture (0.908). The OR rule adds 3 caught fakes but 7 false alarms. Each stage brings its own false alarms, and the union accumulates them: CUPID alone adds 8 on DeepSpeak (§3.2). This is the price of the OR rule with independent thresholds.

## 3. Remaining errors

### 3.1 Missed fakes (15)

**DeepSpeak: all 12 misses come from a single identity, POI 229.** 12 of its 19 fakes are missed, while the other 11 DeepSpeak identities have no missed fakes at all. The misses are:
- 4 avatars with the real voice (HelloMeme, LivePortrait);
- 2 LatentSync lip-syncs with the real voice;
- 6 fakes with TTS audio: 5 lip-syncs (LatentSync, Diff2Lip; Speechify, ElevenLabs) and 1 MEMO avatar (PlayHT).

The failure analysis had already flagged 229 as an identity with bad references:
- its 10 references are all short read sentences, giving only 18 MOTIF windows;
- MOTIF's leave-one-out spread on the global branch is **σ = 0.020, about 10× the DeepSpeak median (0.0022)**;
- a wide calibration compresses every z-score towards 0, so MOTIF's z for these fakes stays between −0.4 and −1.3, above the −1.59 threshold;
- CUPID's z values are also mild (−0.1 to −2.6), and SV's z for the 6 TTS fakes ranges from +0.9 to −2.9: two of them are just above the −3 threshold.

All four branches calibrate on the same references, so a single poorly enrolled identity defeats all of them at once. This is an enrolment problem, not a detector problem. The fix is longer and more varied references (read and spontaneous speech, more than one session). A simple check at enrolment time, the spread of the leave-one-out scores, would have flagged 229 before testing.

**FakeAVCeleb: 3 Wav2Lip lip-syncs with real audio** (`FakeVideo-RealAudio`, identities id00032, id00184, id00618).
- This is MOTIF's known blind spot: low-resolution lip-sync. MOTIF's z ranges from −0.13 to +0.90, against a threshold of −0.22.
- Because the audio is real, anti-spoofing cannot catch them by design. SV is close only on id00032 (z −2.56).

### 3.2 False alarms (17)

**DeepSpeak, 13 of 96 genuine videos:**

| Flagged by | n | Videos |
|---|---|---|
| CUPID | 8 | 4 from POI 290, 2 from 227, 1 each from 284 and 285. 7 of 8 are unscripted or long-scripted |
| Anti-spoofing | 2 | 227, 231, short read sentences (P = 0.72, 0.59) |
| Speaker verification | 2 | 249 (z −7.8), 254 (z −3.5) |
| MOTIF | 1 | 231, unscripted |

- **Spontaneous speech is the main cause:** 6 of the 24 unscripted genuine videos (25%) are flagged, against 5 of the 66 short read sentences (8%).
- **Why:** the references are almost only short read sentences. A spontaneous video looks, moves and sounds different from them, so the appearance and motion detectors call it "not the POI".
- **Same cause as above:** reference coverage, here on the genuine side.

**FakeAVCeleb, 4 of 15 genuine videos:** 3 flagged by MOTIF (z −1.66, −1.14, −0.44, against a threshold of −0.22) and 1 by CUPID (z −4.3).
- FakeAVCeleb has a single genuine video per identity, and its references come from VoxCeleb2, i.e. different recordings and sessions.
- Session mismatch between references and test therefore weighs heavily, and the threshold of −0.22 leaves little margin.
- With only 15 genuine videos, this rate has a wide uncertainty: 4/15 has a 95% CI of roughly 8–55%.

### 3.3 What the thresholds can and cannot fix

The table below changes one threshold at a time and recomputes the decision from the saved scores. It is **tuned on the test set**: it only shows the trade-off, and it is not a result to report.

| Variant | DS missed / false alarms | FAV missed / false alarms |
|---|---|---|
| Architecture as run | 12 / 13 | 3 / 4 |
| CUPID z < −5 | 13 / 10 | 3 / 4 |
| CUPID removed | 14 / 10 | 3 / 4 |
| Anti-spoofing P ≥ 0.8 | 13 / 11 | 4 / 4 |
| CUPID z < −5 and anti-spoofing P ≥ 0.8 | 14 / 8 | 4 / 4 |
| Anti-spoofing removed | 13 / 11 | **10** / 4 |

- **Stricter thresholds trade false alarms for misses** almost one for one, with small gains in BA (at best 0.930 on DeepSpeak).
- **Anti-spoofing is essential on FakeAVCeleb:** without it, 7 more fakes are missed.
- **None of the variants touches POI 229 or the FakeAVCeleb genuine videos.** Both are reference problems, so the remaining errors call for better enrolment, not new thresholds.

## 4. Timing

### 4.1 Cost per video of each branch

| Branch | Separate run (own notebook) | In the architecture (Kaggle T4, median per video) |
|---|---|---|
| Speaker verification | not logged | 0.03 s |
| Anti-spoofing | not logged | 0.03 s |
| CUPID | 0.62 s median (Kaggle T4, 789 videos; DS 0.87 s, FAV 0.57 s) | 0.66 s (DS test 0.73 s, FAV 0.50 s) |
| MOTIF | DS 8.1 s, FAV 4.6 s median (Colab, 378 logged videos) | 4.5 s (DS test 6.1 s, FAV 4.1 s) |

MOTIF is about 150× slower than the audio stages, and about 7× slower than CUPID.

### 4.2 Whole run: cascade vs every branch on every video

| | Wall-clock time |
|---|---|
| Setup (environment from cache) + download of the 789 videos | about 18 min |
| Stages, cascade (as run) | **52 min**: MOTIF 44.5, CUPID 7.1, SV 0.5, anti-spoofing 0.2 |
| Stages, every branch on every video (projected from the same per-video costs) | about 100 min: MOTIF 88, CUPID 11, audio 1 |
| **Total run** | **70 min** (instead of about 2 h without the cascade) |

**Mean cost per test video** (the references are enrolled once per POI):

| | Cascade | Every branch | Saving |
|---|---|---|---|
| DeepSpeak | 4.3 s | 10.0 s | −57% |
| FakeAVCeleb | 0.8 s | 5.1 s | −84% |

**Why the cascade pays off:**
- the slow stage (MOTIF) runs last, on only 39% of DeepSpeak and 15% of FakeAVCeleb test videos;
- the two audio stages, which cost almost nothing, close most of FakeAVCeleb.

The decisions are identical in every order. Placing MOTIF first would give the same 488/520 at 2× (DeepSpeak) to 5× (FakeAVCeleb) the cost per test video.

## 5. Summary

- **End to end, frozen, without fitting on the test datasets** (apart from MOTIF's thresholds), the four-branch cascade gets **488/520 correct**: BA 0.908 on DeepSpeak and 0.858 on FakeAVCeleb, in **70 min for the whole subset** on a single T4.
- **The branches are complementary across datasets:**
  - visual branches (MOTIF first) on DeepSpeak;
  - speaker verification and anti-spoofing on FakeAVCeleb and voice swaps.
- **The OR rule costs false alarms** on DeepSpeak: MOTIF alone has a higher BA there.
- **Almost all remaining errors trace back to the references:**
  - one poorly enrolled identity (229) gives all 12 DeepSpeak misses;
  - spontaneous speech, absent from the references, gives most DeepSpeak false alarms;
  - session mismatch with the VoxCeleb2 references gives the FakeAVCeleb false alarms.
- **Next steps:**
  - richer enrolment: longer, varied speech and more than one session;
  - a reference-quality check (LOO spread) at enrolment;
  - thresholds validated outside the test data, which is what the full-manifest run provides.
