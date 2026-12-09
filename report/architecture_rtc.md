# Full architecture through real video calls (Meet, Teams, Zoom)

> **Run:** `kaggle/full_architecture.ipynb` with `DATASET = "rtc"`, stages in the order SV → anti-spoofing → CUPID → MOTIF (Kaggle T4, 8/12, 1 h 44 min). The four stages run on every video (`CASCADE = False`), so each stage can also be read on its own. The final decision is the same OR rule as in the cascade.
> **Data:** 104 test clips (DeepSpeak: 8 identities, 16 genuine, 40 fake; FakeAVCeleb: 8 identities, 8 genuine, 32 fake visual + 8 RVFA). Each clip is seen in 4 versions: the original file (**clean**), and the same file played into a real call and recorded at the receiver (**Meet**, **Teams**, **Zoom**; sessions of 3/12).
> **References:** 10 genuine clips per identity, used either as clean files or **passed through Meet themselves** (new call of 7/12, VP9, 717p, 1.5 Mbps; 155 of 160 references usable). The condition **meet_matched** scores Meet clips against these Meet references. §3 also scores the Teams and Zoom clips against the Meet references: this is recomputed offline from the cached features of the same run (`results/architecture/rtc_run/rescore_cross_reference.py`), and it reproduces the run's own conditions with no change of decision.
> **Thresholds:** unchanged from the subset run (SV z < −3, anti-spoofing P ≥ 0.539, CUPID z < −3, MOTIF z ≤ −1.59 DS / −0.22 FAV).
> **Outputs:** `results/architecture/rtc_run/` (`results.csv` per clip and condition, `summary.csv`, `stage_alone.csv`, `stage_by_attack.csv`, `stage_cost.csv`; `cross_reference_scores.csv` for §3); `results/architecture/rtc_compression_run/` for §4 (offline H.264 at CRF 23 and 40, second run of 8/12, 1 h 02 min).

## 1. Final decision

| | Condition | References | Fakes missed | False alarms | BA |
|---|---|---|---|---|---|
| DeepSpeak | clean | clean | 0 / 40 | 3 / 16 | 0.906 |
| | Meet | clean | 0 / 40 | **16 / 16** | 0.500 |
| | Teams | clean | 0 / 40 | **16 / 16** | 0.500 |
| | Zoom | clean | 0 / 40 | **16 / 16** | 0.500 |
| | **Meet** | **Meet** | 1 / 40 | **4 / 16** | **0.863** |
| FakeAVCeleb | clean | clean | 2 / 40 | 4 / 8 | 0.725 |
| | Meet | clean | 1 / 40 | 5 / 8 | 0.675 |
| | Teams | clean | 1 / 40 | 6 / 8 | 0.613 |
| | Zoom | clean | 2 / 40 | 4 / 8 | 0.725 |
| | Meet | Meet | 2 / 40 | 4 / 8 | 0.725 |

**Both datasets together (104 test clips per condition):**

| Condition | References | Accuracy | Balanced accuracy |
|---|---|---|---|
| clean | clean | **91.3%** (95/104) | **84.2%** |
| Meet | clean | 78.8% (82/104) | 55.6% |
| Teams | clean | 77.9% (81/104) | 53.5% |
| Zoom | clean | 78.8% (82/104) | 57.1% |
| *Calls, mean of the three* | *clean* | *78.5% (245/312)* | *55.4%* |
| **Meet** | **Meet** | **89.4%** (93/104) | **81.5%** |

Plain accuracy is misleading here. 72 of the 104 clips are fake, so a detector that flags everything already scores 69%. That is what happens on DeepSpeak with clean references: 71.4% accuracy, but exactly 50% balanced accuracy. Balanced accuracy is therefore the figure to report.

- **With clean references, a call makes every DeepSpeak genuine clip look fake.** No fake gets through, but the detector flags everything, so it is useless.
- **Passing the references through the same call fixes almost all of it.** False alarms drop from 16/16 to 4/16, close to the 3/16 of the clean files, at the cost of 1 missed fake.
- **FakeAVCeleb barely changes** (0–2 extra false alarms). Its false alarms come from MOTIF's tight −0.22 threshold, which already fails on the clean files.

## 2. Which stage breaks, and which survives

AUC of each stage against the final label (video or audio fake). In brackets: median z of the **genuine** clips; around 0 means they look like the references.

| | Condition | SV | Anti-spoofing (audio AUC) | CUPID | MOTIF |
|---|---|---|---|---|---|
| DeepSpeak | clean | 0.72 (+0.3) | 0.73 | **0.99** (+0.2) | **0.99** (+0.2) |
| | Meet | 0.62 (+0.1) | 0.70 | 0.88 (−3.6) | 0.83 (−5.5) |
| | Teams | 0.48 (−0.5) | 0.67 | 0.87 (−4.2) | 0.79 (−6.2) |
| | Zoom | 0.51 (−0.1) | 0.73 | 0.80 (−6.4) | 0.75 (−9.3) |
| | Meet, Meet refs | 0.62 (+0.4) | 0.70 | **0.96** (−0.2) | **0.96** (+0.3) |
| FakeAVCeleb | clean | **0.93** (−0.1) | **1.00** | 0.57 (−1.0) | 0.63 (−0.2) |
| | Meet | 0.93 (+0.1) | 0.97 | 0.54 (−1.0) | 0.61 (−0.4) |
| | Teams | 0.90 (−0.6) | 0.97 | 0.56 (−0.9) | 0.61 (−0.6) |
| | Zoom | 0.94 (0.0) | 0.97 | 0.54 (−0.9) | 0.62 (−0.3) |
| | Meet, Meet refs | 0.94 (+0.3) | 0.97 | 0.63 (−0.6) | 0.64 (−0.2) |

What each stage flags on its own (DeepSpeak, out of 16 genuine clips):

| Stage | clean | Meet | Teams | Zoom | Meet, Meet refs |
|---|---|---|---|---|---|
| SV | 0 | 0 | 1 | 1 | 0 |
| Anti-spoofing | 1 | 0 | 1 | 0 | 0 |
| CUPID | 0 | 10 | 12 | **16** | 3 |
| MOTIF | 2 | 15 | **16** | **16** | 1 |

- **The visual stages break, the audio stages do not.** CUPID and MOTIF compare the face with clean, single-session references. The call adds compression, rescaling and frame drops, and the genuine clips move to z ≈ −4 to −9, past the thresholds. The worse the call, the bigger the shift: Meet < Teams < Zoom. MOTIF reproduces the MOTIF-only RTC analysis (AUC 0.99 → 0.75–0.83).
- **Speaker verification and anti-spoofing are stable.** The genuine clips stay around z ≈ 0 and P ≈ 0.02–0.05, with at most 1 false alarm per condition on DeepSpeak. The anti-spoofing model was trained with Opus augmentation, the codec these platforms use, and keeps its audio AUC (DS 0.67–0.73, FAV 0.97–1.00).
  - The one weak spot is the **Teams FakeAVCeleb session**, received at 329p with low bitrate. There, anti-spoofing flags 3 of the 8 genuine clips (P = 0.63, 0.66, 0.93), against 0–1 in the other conditions.
- **The audio stages alone are not enough on DeepSpeak.** They miss 27–32 of the 40 fakes in every condition, because most DeepSpeak fakes keep the real voice or clone it with commercial TTS. On FakeAVCeleb they carry the result in every condition (SV + anti-spoofing miss 2–4 of 40).
- **The visual drift is a reference mismatch, not lost information.** With Meet references, the same received clips go back to AUC 0.96 for both CUPID and MOTIF. Genuine median z returns to −0.2 / +0.3. In other words, the face still carries the cue after the call, but the references must have gone through the same channel. The clip that MOTIF still flags (`deepspeak_c19`, POI 394) is already a false alarm on the clean file.

## 3. Is any call enough? Meet references on Teams and Zoom clips

The references were recorded through Meet only. Scoring the Teams and Zoom clips against them tells whether enrolling through *a* call is enough, or whether it must be the *same* platform.

| | Test clips | References | Fakes missed | False alarms | BA | Genuine median z, CUPID / MOTIF |
|---|---|---|---|---|---|---|
| DeepSpeak | Meet | clean → **Meet** | 0 → 1 / 40 | 16 → **4** / 16 | 0.50 → **0.86** | −3.6 / −5.5 → −0.2 / +0.3 |
| | Teams | clean → **Meet** | 0 → 1 / 40 | 16 → **2** / 16 | 0.50 → **0.93** | −4.2 / −6.2 → +0.2 / −0.1 |
| | Zoom | clean → **Meet** | 0 → 0 / 40 | 16 → **11** / 16 | 0.50 → 0.66 | −6.4 / −9.3 → −2.9 / −1.9 |
| FakeAVCeleb | Meet | clean → Meet | 1 → 2 / 40 | 5 → 4 / 8 | 0.68 → 0.73 | |
| | Teams | clean → Meet | 1 → 1 / 40 | 6 → 7 / 8 | 0.61 → 0.55 | |
| | Zoom | clean → Meet | 2 → 2 / 40 | 4 → 5 / 8 | 0.73 → 0.66 | |

Both datasets together, balanced accuracy with clean → Meet references: **Meet 55.6% → 81.5%, Teams 53.5% → 80.0%, Zoom 57.1% → 65.4%**.

- **Teams recovers completely with Meet references** (DeepSpeak false alarms 16/16 → 2/16). Both are WebRTC calls at similar quality (the Teams DeepSpeak session arrived at ~690p, Meet at ~720p). The references only need to have gone through a *similar* channel, not the very same platform.
- **Zoom recovers only in part** (16/16 → 11/16). The genuine clips move back halfway (CUPID −6.4 → −2.9, MOTIF −9.3 → −1.9), but they stay past the thresholds. Zoom uses its own codec and pipeline, and leaves a different mark than Meet.
- **FakeAVCeleb does not improve.** Its errors come from MOTIF's −0.22 threshold, already on the clean files. On Teams, where that session arrived at only ~330p against ~720p for the references, it even gets one false alarm worse.
- **In practice:** an enrollment recorded through one WebRTC call carries over to another call of similar quality. A different codec (Zoom) or a much lower resolution does not get the same benefit. The safe choice remains enrolling on the platform and quality of the meeting itself.

## 4. Is the call just compression? Offline H.264 on the clean clips

A second run (8/12, 1 h 02 min, `COMPRESS = [23, 40]`) re-encoded the clean test clips with H.264 at CRF 23 (mild) and CRF 40 (heavy), same resolution and frame rate, audio copied unchanged. The references stay clean, as in the call conditions with clean references. Its clean condition reproduces the first run exactly (all scores identical), so the two runs can be read side by side.

| | Condition | CUPID AUC (genuine median z) | MOTIF AUC (genuine median z) | False alarms | BA |
|---|---|---|---|---|---|
| DeepSpeak | clean | 0.99 (+0.2) | 0.99 (+0.2) | 3 / 16 | 0.906 |
| | CRF 23 | **1.00** (+0.1) | 0.96 (−0.5) | 6 / 16 | 0.813 |
| | CRF 40 | 0.85 (−5.4) | 0.73 (−10.1) | **16 / 16** | 0.500 |
| | Meet / Teams / Zoom | 0.80–0.88 (−3.6 to −6.4) | 0.75–0.83 (−5.5 to −9.3) | **16 / 16** | 0.500 |
| FakeAVCeleb | clean | 0.58 (−1.0) | 0.69 (−0.2) | 4 / 8 | 0.725 |
| | CRF 23 | 0.60 (−0.9) | 0.68 (−0.3) | 4 / 8 | 0.725 |
| | CRF 40 | 0.59 (−1.2) | 0.65 (−0.3) | 4 / 8 | 0.725 |

No fake is missed in any DeepSpeak condition; FakeAVCeleb misses the same 2 of 40 throughout. Both datasets together, balanced accuracy is **84.2% clean, 77.9% at CRF 23, 57.1% at CRF 40**, against 53.5–57.1% after the calls.

- **Mild compression is almost harmless.** At CRF 23 CUPID is unaffected (AUC 1.00) and MOTIF loses little (0.99 → 0.96). The net +3 false alarms come from MOTIF: 4 genuine clips at z ≈ −0.7 to +0.5 on the clean file drop by 1.3–2.6 and land just past its tight −1.59 threshold (z −1.8 to −2.3), while 1 clean false alarm (`deepspeak_c56`) goes back below it. A slightly looser MOTIF threshold would absorb most of this.
- **Heavy compression reproduces the call almost exactly.** At CRF 40 every DeepSpeak genuine clip is flagged (CUPID 13/16, MOTIF 16/16 on their own), and the genuine clips drift to z ≈ −5 (CUPID, between Teams and Zoom) and −10 (MOTIF, slightly past Zoom). AUCs (CUPID 0.85, MOTIF 0.73) fall in the same range as the calls. So the call's effect on the face stages is explained mainly by the loss of detail from low-bitrate coding, not by something specific to WebRTC (frame drops, rescaling), which comes on top.
- **The audio stages are untouched** (identical scores: the audio track is copied), so this test isolates the visual side.
- **FakeAVCeleb is insensitive to compression.** Its sources are already low-resolution and compressed, and its errors come from MOTIF's −0.22 threshold, not from video quality.
- **Practical consequence:** the face stages tolerate the compression of a normal upload or a good stream, but not a starved one. Since in a call the bitrate is set by the network and not by the user, the references must be degraded in the same way (§1, §3), or the thresholds re-calibrated per quality level.

## 5. Remaining errors with Meet references

**Where the 84.2% → 81.5% drop comes from.** Compared clip by clip with the original files, the errors go from 9 to 11: 5 new errors, 3 fixed and 6 shared by both. Note that both the test clip (now received through Meet) and the references change here.

| Clip | Label | Change | Stage | Score: original → Meet | Threshold |
|---|---|---|---|---|---|
| DS `c30` (394) | genuine | new false alarm | CUPID | −0.92 → −4.01 | −3 |
| DS `c47` (293) | genuine | new false alarm | CUPID | +0.81 → −3.01 | −3 |
| DS `c44` (284) | lip-sync | new miss | MOTIF | −2.24 → −1.46 | −1.59 |
| FAV `c09` (id03781) | genuine | new false alarm | MOTIF | +0.24 → −0.29 | −0.22 |
| FAV `c22` (id05231) | lip-sync | new miss | SV | −3.60 → −2.52 | −3 |
| DS `c56` (333) | genuine | fixed | MOTIF | −1.69 → +0.23 | −1.59 |
| FAV `c06` (id01216) | genuine | fixed | MOTIF | −0.37 → −0.18 | −0.22 |
| FAV `c38` (id03781) | lip-sync + TTS | fixed | Anti-spoofing | P 0.28 → 0.89 | 0.539 |

- **4 of the 5 new errors sit right at the threshold**, with a margin under 0.15. With 16 + 8 genuine clips, one or two such flips already move balanced accuracy by about 3 points. The drop is therefore noise around fixed thresholds rather than a systematic failure.
- **The one clear case is CUPID on `c30` (z = −4.01).** Together with `c47`, it shows CUPID is the least stable stage after a call, even with matched references.
- **The 6 errors shared by both conditions do not depend on the call.** They are:
  - MOTIF on DS `c19`;
  - DS `c06`, flagged by anti-spoofing on the original file and by CUPID after Meet;
  - MOTIF's −0.22 threshold on FAV `c14` and `c40`;
  - SV on FAV `c42` (session mismatch);
  - the Wav2Lip miss on FAV `c47`.

The remaining errors with Meet references:

- **DeepSpeak: 4 false alarms.**
  - 3 come from CUPID, just past the threshold (z = −3.01, −3.98, −4.01).
  - 1 comes from MOTIF: `c19`, the same clip it already flags on the clean file.
  - Without CUPID, the same run gives 1 false alarm and 2 missed fakes. This was tuned on the test data, so it only illustrates the trade-off. It is consistent with the subset, where CUPID was also the main source of DeepSpeak false alarms.
- **DeepSpeak: 1 missed fake.** It is a lip-sync of POI 284: MOTIF z = −1.46 (threshold −1.59), CUPID −1.60.
- **FakeAVCeleb: 4 false alarms, all present on the clean files too.**
  - 3 come from MOTIF's −0.22 threshold.
  - 1 comes from SV (`id01544`, z ≈ −4 to −6 in every condition): a session mismatch with its VoxCeleb2 references.
- **FakeAVCeleb: missed fakes** are Wav2Lip lip-syncs with real audio from `id03781` and `id05231`. This is MOTIF and CUPID's known blind spot, and it happens with or without the call.

## 6. Timing

Both runs were on Kaggle T4, with every stage on every clip (`CASCADE = False`), so that each stage could be read on its own.

| | Run 1: calls (`rtc_run`) | Run 2: offline compression (`rtc_compression_run`) |
|---|---|---|
| Conditions | clean, Meet, Teams, Zoom, Meet with Meet references | clean, CRF 23, CRF 40 |
| Clips scored | 416 distinct test clips (520 test scores: Meet clips are scored twice) + 315 references | 312 tests + 160 references |
| **Wall-clock time** | **1 h 44 min** | **1 h 02 min** |
| Stage time | 98.5 min: MOTIF 87.2, CUPID 10.5, SV 0.5, anti-spoofing 0.3 | 54.9 min: MOTIF 48.6, CUPID 5.8, SV 0.3, anti-spoofing 0.2 |

The rest of the wall-clock time is setup (environment from cache) and reading the input datasets. A clip used by several conditions is processed once, so for example the clean references are shared by the clean, Meet, Teams and Zoom conditions.

**Cost per clip (median, seconds):**

| Stage | Clean | Meet | Teams | Zoom | CRF 23 | CRF 40 | References, clean | References, Meet |
|---|---|---|---|---|---|---|---|---|
| SV | 0.04 | 0.03 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.03 |
| Anti-spoofing | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | — | — |
| CUPID | 0.60 | 0.89 | 0.83 | 0.83 | 0.60 | 0.57 | 0.70 | 0.87 |
| MOTIF | 5.1 | 6.6 | 6.5 | 6.7 | 5.2 | 5.1 | 4.8 | 6.0 |

- **Clips received through a call cost about 30% more in the face stages** (MOTIF 5.1 → 6.5–6.7 s, CUPID 0.6 → 0.8–0.9 s), including the references recorded through Meet. Offline compression does not change the cost. The difference therefore comes from the received recordings themselves, not from their quality. It may come from longer or higher-frame-rate recordings, but this was not checked.
- **MOTIF is 89% of the stage time.** It is about 150–200× slower than the audio stages and 7–8× slower than CUPID. On DeepSpeak it costs more per test clip (7.9 s) than on FakeAVCeleb (5.0 s).
- **Enrollment is a one-off cost:** the 160 clean references took 15 min of MOTIF and 2 min of CUPID, and the 155 Meet references 18 min and 2.4 min.

**With the cascade.** These runs computed every stage on every clip. Replaying the cascade order (SV → anti-spoofing → CUPID → MOTIF) on the saved scores gives the share of test clips that would reach MOTIF:

| Condition | clean | CRF 23 | CRF 40 | Meet | Teams | Zoom | Meet, Meet refs |
|---|---|---|---|---|---|---|---|
| Test clips reaching MOTIF | 30% | 29% | 13% | 15% | 12% | 8% | 28% |

- With the cascade, MOTIF would run on 8–30% of the test clips, so the cost per test clip would drop by 70–90% in every condition.
- The low shares after calls with clean references are not a real saving: CUPID is flagging the genuine clips there. With matched references (28%) the share is back to the clean level.
- The final decisions are the same with or without the cascade, because the OR rule does not depend on the order.

## 7. Takeaways

- **Calls do not hide the fakes, but they turn the visual detectors against genuine users.** With clean references, CUPID and MOTIF flag 100% of DeepSpeak genuine clips after Teams and Zoom (MOTIF 94% after Meet), so the whole architecture flags everything.
- **Enrolling the user through the call is the fix.** References passed through Meet bring the architecture from 16/16 to 4/16 false alarms (BA 0.50 → 0.86), against 3/16 (BA 0.91) on the original files. On both datasets together, balanced accuracy goes from 84.2% without a call, to 55.4% after a call with clean references, and back to 81.5% with references passed through Meet. The same Meet references also fix Teams (BA 53.5% → 80.0%), but only partly fix Zoom (57.1% → 65.4%). An enrollment through one call therefore carries over to a similar call, but not to a different codec. In practice, the system should enroll each participant in the first minutes of the meeting, through the same platform, not from studio recordings.
- **Most of the call's damage is compression.** Re-encoding the clean clips offline at CRF 40 reproduces the call result (DeepSpeak false alarms 16/16, BA 57.1% on both datasets together, as for Zoom), while CRF 23 costs only 3 extra false alarms (BA 77.9%). The face stages are robust to normal compression but not to low-bitrate streaming.
- **The audio branch is the robust part:** it is unaffected by the channel and keeps FakeAVCeleb covered in every condition. However, it cannot replace the visual branch on modern DeepSpeak fakes.

**Limitations.** Small sample (8 + 8 identities, 16 + 8 genuine clips per condition). Call-received references exist for Meet only: the Teams and Zoom reference calls could not be used (Teams arrived at 180p). So same-platform enrollment is measured on Meet, and Teams and Zoom are tested with Meet references only. The tests and the references come from different call sessions (3/12 and 7/12), so the matched result already includes session-to-session variation. Thresholds come from the clean subset; MOTIF's are set on test data.
