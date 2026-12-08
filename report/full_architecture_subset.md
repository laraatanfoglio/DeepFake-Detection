# Full architecture on the MOTIF subset: results, timing, remaining errors

> **Run:** `kaggle/full_architecture.ipynb` on Kaggle T4, running end to end on raw videos (download, all four detectors, and final decision), 6/12.
> **Data:** 789 videos from the MOTIF failure-analysis subset, covering 27 identities with 10 genuine references each and **520 test videos**. DeepSpeak includes 12 identities with 96 genuine and 245 fake videos. FakeAVCeleb includes 15 identities with 15 genuine and 164 fake videos (149 visual fakes plus 15 RVFA clips, which pair real video with a cloned voice).
> **Label:** A video is labeled fake if either its video track **or** its audio track is manipulated.
> **Outputs:** `results/architecture/subset_run/`, containing per-video `results.csv`, `summary.csv`, `stage_by_attack.csv`, `stage_cost.csv`, and `timings.csv`.

## 1. The architecture

The four detectors operate as an **OR cascade**: a video is classified as fake as soon as any single stage flags it, and all subsequent stages are skipped for that clip. While the execution order does not change the final classification, it heavily impacts computational cost (Section 4). The run uses the cheapest order first:

| # | Stage | Cue | Fake if | Threshold set on |
|---|---|---|---|---|
| 1 | **Speaker verification** (WavLM-Base+ SV, frozen) | Is it the POI's voice? | LOO z < −3 vs the POI's references | Fixed a priori |
| 2 | **Anti-spoofing** (WavLM-Base+ + LoRA, trained on ASVspoof 5 + In-the-Wild) | Is the voice synthetic? | P(fake) ≥ 0.539 | EER on its own validation set (no test data) |
| 3 | **CUPID** (frozen) | Face appearance | LOO z < −3 | Fixed a priori |
| 4 | **MOTIF** (frozen, global + mouth branch) | Face and lip motion | z ≤ −1.59 (DS), −0.22 (FAV) | Dataset EER **on these test videos** (optimistic) |

All four models are either frozen or trained exclusively on external datasets, meaning nothing is fitted on DeepSpeak or FakeAVCeleb. The sole exception is MOTIF's decision threshold, which comes from the failure analysis on this same subset. Running on the full manifest (3,529 videos) removes this threshold bias for roughly 78% of the dataset.

## 2. Results

### 2.1 Final decision

| | Fakes missed | False alarms | Balanced accuracy |
|---|---|---|---|
| DeepSpeak | 12 / 245 (4.9%) | 13 / 96 (13.5%) | 0.908 |
| FakeAVCeleb | 3 / 164 (1.8%) | 4 / 15 (26.7%) | 0.858 |
| **Total** | **15 / 409** | **17 / 111** | **488 / 520 correct (93.8%)** |

To verify consistency, an end-to-end architecture run is compared against the separate single-branch runs across every test video. CUPID and speaker verification produce identical outputs (maximum difference below $10^{-4}$), and MOTIF reaches a correlation of 0.9998 (only 19 of 159 videos shift by up to 0.75 in z-score, and none crosses the decision boundary). Anti-spoofing also matches on nearly all clips, except for 9 videos whose decisions change. In the standalone evaluation, clips were scored in batches by padding shorter tracks with zeros without an attention mask; inside the full architecture, each clip is evaluated individually just as in training, yielding much lower $P(\text{fake})$ scores on those 9 clips while keeping the overall detection AUC unchanged (0.79 on DeepSpeak and 1.00 on FakeAVCeleb). The net effect is one fewer false alarm than reconstructing the cascade from separate runs, improving total accuracy from 487 to 488 correct predictions out of 520.

### 2.2 Each branch alone vs the architecture

The table below reports standalone performance from the separate per-branch runs across all 520 test videos using the same operating thresholds. AUC is measured against the overall video-or-audio fake label, with modality-specific AUC shown in brackets (video label for CUPID and MOTIF; audio label for anti-spoofing).

| Branch | AUC DS | AUC FAV | Caught DS | Caught FAV | False alarms DS | False alarms FAV |
|---|---|---|---|---|---|---|
| CUPID | 0.929 | 0.714 (0.738) | 179 / 245 | 37 / 164 | 8 / 96 | 1 / 15 |
| MOTIF | **0.981** | 0.770 (0.794) | **230 / 245** | 115 / 164 | 6 / 96 | 4 / 15 |
| Speaker verification | 0.655 | **0.987** | 48 / 245 | **138 / 164** | 2 / 96 | 0 / 15 |
| Anti-spoofing | 0.595 (0.780) | 0.793 (0.999) | 44 / 245 | 77 / 164 | 3 / 96 | 0 / 15 |

Looking at cumulative detection in the exact order of the cascade shows how each stage progressively filters the dataset:

| After stage | DS caught | DS false alarms | DS videos reaching it | FAV caught | FAV false alarms | FAV videos reaching it |
|---|---|---|---|---|---|---|
| 1 · SV | 48 | 2 | 341 (100%) | 138 | 0 | 179 (100%) |
| 2 · + anti-spoofing | 76 | 4 | 291 (85%) | 149 | 0 | 41 (23%) |
| 3 · + CUPID | 196 | 12 | 261 (77%) | 151 | 1 | 30 (17%) |
| 4 · + MOTIF | **233** | **13** | 132 (39%) | **161** | **4** | 27 (15%) |

These numbers show that DeepSpeak and FakeAVCeleb rely on completely different modalities. On DeepSpeak, the visual detectors do almost all the work, with MOTIF alone catching 230 of 245 fakes, while **the audio detectors remain weak because most DeepSpeak fakes either mantain the target speaker's genuine voice or clone it with high commercial fidelity**. On FakeAVCeleb, the situation is reversed: speaker verification alone catches 138 of 164 fakes with zero false alarms because **most face-swaps and lip-syncs carry another speaker's voice, whereas MOTIF struggles on low-resolution Wav2Lip manipulations**. Neither family of detectors works well across both datasets on its own, whereas the combined architecture achieves strong balanced accuracy on both (0.908 and 0.858). On FakeAVCeleb, combining branches lifts balanced accuracy from 0.717 (MOTIF alone) to 0.858 and cuts missed fakes from 49 down to 3, while also protecting against voice-swap attacks that visual detectors cannot see by design (catching 172/192 swaps on DeepSpeak and 28/30 on FakeAVCeleb in our stress test). The trade-off appears on DeepSpeak alone, where MOTIF reaches a higher balanced accuracy (0.938) than the full cascade (0.908): combining four independent thresholds under an OR rule catches 3 extra fakes at the cost of 7 additional false alarms, mostly introduced by CUPID.

## 3. Remaining errors

### 3.1 Missed fakes (15)

On DeepSpeak, every single missed fake in the 520-video subset (12 of 12) belongs to one identity, **POI 229**, where 12 out of 19 fake videos pass all four detectors while the other 11 identities have zero misses. Those 12 clips consist of 4 real-voice avatars (HelloMeme and LivePortrait), 2 real-voice LatentSync lip-syncs, and 6 TTS fakes (5 LatentSync or Diff2Lip lip-syncs generated with Speechify or ElevenLabs, plus 1 MEMO avatar generated with PlayHT). POI 229 was already flagged during failure analysis for poor reference enrollment: its 10 reference clips are all short read sentences yielding only 18 MOTIF windows, and MOTIF's leave-one-out spread on the global branch reaches $\sigma = 0.020$, roughly $10\times$ wider than the DeepSpeak median of 0.0022. Because all four reference-calibrated detectors normalize scores against that inflated variance, every z-score is compressed toward zero: MOTIF z-scores stay between −0.4 and −1.3 (above the −1.59 cutoff), CUPID z-scores sit between −0.1 and −2.6, and speaker verification z-scores for the 6 TTS clips range from +0.9 to −2.9 (leaving two just above the −3 threshold). This is purely an enrollment issue rather than a model failure, and it could be caught automatically at enrollment time by checking leave-one-out spread and requiring longer, more varied reference recordings across multiple sessions.

On FakeAVCeleb, the remaining 3 missed fakes are low-resolution Wav2Lip lip-syncs with genuine audio (`FakeVideo-RealAudio` for identities `id00032`, `id00184`, and `id00618`). Low-resolution lip-sync is MOTIF's known visual blind spot, where z-scores stay between −0.13 and +0.90 against the −0.22 threshold. Because the audio track is genuine speech, anti-spoofing cannot flag these clips by design, and speaker verification comes close only on `id00032` (`sv_z = −2.56`).

### 3.2 False alarms (17)

On DeepSpeak, 13 of the 96 genuine test videos trigger false alarms across the four stages:

| Flagged by | n | Videos |
|---|---|---|
| CUPID | 8 | 4 from POI 290, 2 from 227, 1 each from 284 and 285. 7 of 8 are unscripted or long-scripted |
| Anti-spoofing | 2 | 227, 231, short read sentences (P = 0.72, 0.59) |
| Speaker verification | 2 | 249 (z −7.8), 254 (z −3.5) |
| MOTIF | 1 | 231, unscripted |

Spontaneous speech is the primary driver of these false positives: 6 of the 24 unscripted genuine videos (25%) are falsely flagged, compared to only 5 of the 66 short read sentences (8%). Because the enrollment references consist almost exclusively of short read sentences, unscripted clips differ noticeably in facial expression, head motion, and speaking style, causing the appearance and motion models to treat them as impostors.

On FakeAVCeleb, 4 of the 15 genuine videos trigger false alarms, with 3 flagged by MOTIF (`z = −1.66, −1.14, −0.44` against the −0.22 cutoff) and 1 by CUPID (`z = −4.3`). Because FakeAVCeleb contains only one genuine test video per identity and draws its references from different VoxCeleb2 recording sessions, cross-session drift weighs heavily against the tight −0.22 threshold. Given the small sample of 15 genuine videos, this 4/15 rate carries a wide 95% confidence interval of roughly 8% to 55%.

### 3.3 What the thresholds can and cannot fix

To test sensitivity, the table below adjusts one threshold at a time and recomputes decisions from the saved scores. Since these adjustments are evaluated directly on the test set, they serve only to illustrate the trade-off rather than as reportable performance numbers.

| Variant | DS missed / false alarms | FAV missed / false alarms |
|---|---|---|
| Architecture as run | 12 / 13 | 3 / 4 |
| CUPID z < −5 | 13 / 10 | 3 / 4 |
| CUPID removed | 14 / 10 | 3 / 4 |
| Anti-spoofing P ≥ 0.8 | 13 / 11 | 4 / 4 |
| CUPID z < −5 and anti-spoofing P ≥ 0.8 | 14 / 8 | 4 / 4 |
| Anti-spoofing removed | 13 / 11 | **10** / 4 |

Tightening thresholds simply trades false alarms for missed fakes almost one for one, yielding at best a marginal balanced accuracy increase to 0.930 on DeepSpeak. Removing anti-spoofing confirms its critical role on FakeAVCeleb, where missed fakes jump from 3 to 10. Importantly, none of these threshold shifts resolves the errors on POI 229 or the genuine FakeAVCeleb clips, confirming that remaining errors stem from reference coverage and enrollment quality rather than suboptimal cutoffs.

## 4. Timing

### 4.1 Cost per video of each branch

| Branch | Separate run (own notebook) | In the architecture (Kaggle T4, median per video) |
|---|---|---|
| Speaker verification | Not logged | 0.03 s |
| Anti-spoofing | Not logged | 0.03 s |
| CUPID | 0.62 s median (Kaggle T4, 789 videos; DS 0.87 s, FAV 0.57 s) | 0.66 s (DS test 0.73 s, FAV 0.50 s) |
| MOTIF | DS 8.1 s, FAV 4.6 s median (Colab, 378 logged videos) | 4.5 s (DS test 6.1 s, FAV 4.1 s) |

MOTIF is roughly 150× slower than either audio detector and about 7× slower than CUPID.

### 4.2 Whole run: cascade vs every branch on every video

| | Wall-clock time |
|---|---|
| Setup (environment from cache) + download of the 789 videos | About 18 min |
| Stages, cascade (as run) | **52 min**: MOTIF 44.5, CUPID 7.1, SV 0.5, anti-spoofing 0.2 |
| Stages, every branch on every video (projected from the same per-video costs) | About 100 min: MOTIF 88, CUPID 11, audio 1 |
| **Total run** | **70 min** (instead of about 2 h without the cascade) |

Once references are enrolled for each identity, the mean processing time per test video drops substantially under the cascade:

| | Cascade | Every branch | Saving |
|---|---|---|---|
| DeepSpeak | 4.3 s | 10.0 s | −57% |
| FakeAVCeleb | 0.8 s | 5.1 s | −84% |

Running the cascade cuts total runtime nearly in half because the lightweight audio stages resolve most FakeAVCeleb videos immediately, leaving the expensive MOTIF stage to run on only 39% of DeepSpeak and 15% of FakeAVCeleb test clips. Because the OR decision is order-invariant, running MOTIF first would yield the exact same 488/520 accuracy at $2\times$ to $5\times$ the compute cost per video.

## 5. Failure Analysis: Where and Why Audio Models Fail

While combining frozen anti-spoofing with speaker verification (`wavlm-base-plus-sv`) achieves strong overall performance, each audio detector exhibits distinct, complementary blind spots across attack types. Understanding these failures requires separating the two tasks: speaker verification checks *who* is speaking against the target identity's reference clips, whereas anti-spoofing checks *how* the waveform was generated, regardless of speaker identity.

### 5.1 Standalone Speaker Verification (`wavlm-base-plus-sv`)

| Dataset | Attack | Video / Audio | Count | Median cos | Median `sv_z` | Flagged (`sv_z < −3`) |
|---|---|---|---|---|---|---|
| DeepSpeak | `real` | real / real | 96 | 0.947 | +0.533 | 2.1% |
| DeepSpeak | `avatar` | fake / real | 100 | 0.945 | +0.472 | 4.0% |
| DeepSpeak | `lipsync` | fake / real | 25 | 0.944 | +0.638 | 12.0% |
| DeepSpeak | `faceswap` | fake / real | 37 | 0.807 | −10.476 | 81.1% |
| DeepSpeak | `avatar+tts` | fake / fake | 33 | 0.933 | −0.905 | 12.1% |
| DeepSpeak | `lipsync+tts` | fake / fake | 50 | 0.936 | −0.651 | 14.0% |
| DeepSpeak | `swap_closest` | real / fake* | 96 | 0.830 | −8.515 | 79.2% |
| DeepSpeak | `swap_random` | real / fake* | 96 | 0.584 | −21.184 | 99.0% |
| FakeAVCeleb | `real` | real / real | 15 | 0.943 | +0.392 | 0.0% |
| FakeAVCeleb | `faceswap` | fake / real | 44 | 0.807 | −8.297 | 79.5% |
| FakeAVCeleb | `lipsync` | fake / real | 30 | 0.774 | −9.239 | 83.3% |
| FakeAVCeleb | `faceswap+lipsync+tts` | fake / fake | 45 | 0.742 | −12.175 | 93.3% |
| FakeAVCeleb | `lipsync+tts` | fake / fake | 30 | 0.753 | −9.968 | 90.0% |
| FakeAVCeleb | `rvfa` | real / fake | 15 | 0.858 | −3.866 | 60.0% |
| FakeAVCeleb | `swap_closest` | real / fake* | 15 | 0.846 | −4.865 | 73.3% |
| FakeAVCeleb | `swap_random` | real / fake* | 15 | 0.615 | −15.454 | 100.0% |

*\*In voice swaps, the audio waveform is genuine human speech belonging to a different speaker (video-level fake via identity mismatch).*

### 5.2 Root causes of WavLM failures and concrete examples

The sharpest failure mode in the evaluation occurs on DeepSpeak's synthetic speech attacks (`avatar+tts` and `lipsync+tts`), where both audio detectors fail simultaneously on most clips. On the anti-spoofing side, the frozen WavLM detector misses 47 of the 83 synthetic tracks (56.6%), assigning median probabilities of just 0.23 on `avatar+tts` and 0.35 on `lipsync+tts`, well below the 0.539 validation threshold. Unlike FakeAVCeleb, whose legacy RTVC synthesizer leaves spectral and vocoder artifacts that push median $P(\text{fake})$ to 0.92–0.96, DeepSpeak relies on modern commercial zero-shot TTS engines (ElevenLabs, Speechify, and PlayHT). Because the model was trained exclusively on ASVspoof 5 and In-the-Wild, these cleaner commercial waveforms lack the out-of-distribution synthesis traces the classifier learned to flag. At the same time, speaker verification misses 72 of those same 83 DeepSpeak TTS clips (86.7% overall: 87.9% of `avatar+tts` and 86.0% of `lipsync+tts`). While FakeAVCeleb's RTVC degrades vocal timbre enough to drop cosine similarity to 0.742–0.858 and trigger strong negative z-scores (median `sv_z` from −3.87 to −12.18), commercial cloning in DeepSpeak reproduces the target speaker's embedding almost identically to genuine speech. Across DeepSpeak TTS attacks, median cosine similarity stays at 0.933–0.936 compared to 0.947 on real clips, keeping `sv_z` around −0.65 to −0.91. In practice, clips such as `memo/memo-9576-9580-speechify.mp4` (`sv_cos = 0.943`, `sv_z = +1.33`, $P(\text{fake}) = 0.017$) and `diff2lip/diff2lip-10996-10987-elevenlabs.mp4` (`sv_cos = 0.946`, `sv_z = −0.11`, $P(\text{fake}) = 0.022$) sound indistinguishable from the genuine POI to both WavLM branches and are only caught later by the visual detectors.

A second apparent contradiction in the tables arises from attacks where the audio waveform is genuine human speech, but belongs to the wrong person. In the synthetic voice-swap stress test (`swap_closest` and `swap_random`), anti-spoofing flags only 21 of 192 DeepSpeak swaps (10.9%) and 8 of 30 FakeAVCeleb swaps (26.7%). This behavior is expected by design: the donor audio is a real human recording without synthetic artifacts, so anti-spoofing rightly scores it as bona fide speech (for instance, `261-12378__voice_254-14715` receives $P(\text{fake}) = 0.019$), leaving identity verification to catch the mismatch. Conversely, on `faceswap` and `lipsync` clips labeled as having real audio (`label_audio = real`), speaker verification flags 81.1% of DeepSpeak `faceswap` clips and 79.5%–83.3% of FakeAVCeleb `faceswap` and `lipsync` clips. In source-driven video swaps, the dataset retains the *source actor's* genuine voice rather than the target POI's voice: the waveform is non-synthetic for anti-spoofing, yet `sv_z` drops sharply (such as `facefusion/facefusion-12340-10153.mp4` at `sv_z = −24.22` and `facefusion/facefusion-9572-9486.mp4` at `sv_z = −17.34`) because the voice does not match the face shown on screen.

Even when a voice swap or synthetic clip alters the speaker embedding, speaker verification fails whenever the target POI's reference set has wide internal variance or when an impostor's natural timbre sits close to the target. Every single DeepSpeak fake that escaped all four stages on the original 520-video subset (12 of 12, including 6 TTS clips) belongs to **POI 229**, whose 10 short read references exhibit $10\times$ higher leave-one-out variance than the dataset median. That inflated standard deviation compresses `sv_z` (as well as `cupid_z` and `motif_z`) back toward zero: on `diff2lip/diff2lip-12334-12319-elevenlabs.mp4` (`sv_cos = 0.951`, `sv_z = −0.12`, $P = 0.013$) and `latentsync/latentsync-12316-12313-speechify.mp4` (`sv_z = −2.44`, $P = 0.053$), the z-score never crosses the −3.0 rejection boundary. Similarly, in the `swap_closest` stress test, pairing a target with its nearest vocal neighbor in the dataset produces high cosine similarity despite a true identity change, allowing 20 of 96 DeepSpeak swaps and 4 of 15 FakeAVCeleb swaps to pass SV, such as `261-12378__voice_254-14715` (`sv_cos = 0.910`, `sv_z = +0.92`) and `RealVideo-RealAudio__Asian (South)__men__id00103__00241__voice_RealVideo-RealAudio__Asian (South)__men__id00032__00028` (`sv_cos = 0.917`, `sv_z = −0.29`).

On the genuine side, audio false alarms are rare but reveal two clear sensitivities. Frozen anti-spoofing triggers 11 false positives across 258 real-audio clips on DeepSpeak (4.3%) and zero on FakeAVCeleb, appearing both on untouched recordings like `real/232-16155.mp4` ($P = 0.928$) and `real/227-12488.mp4` ($P = 0.833$), and slightly more often (8% vs. 3%) on visual-only manipulations such as `facefusion/facefusion-12408-11857.mp4` ($P = 0.974$) and `diff2lip/diff2lip-16155-16139-real.mp4` ($P = 0.871$), where video re-encoding likely introduces subtle audio compression artifacts. Speaker verification produces only two false alarms on genuine `real` clips, namely `real/249-9574.mp4` (`sv_cos = 0.781`, `sv_z = −7.75`) and `real/254-14729.mp4` (`sv_cos = 0.877`, `sv_z = −3.53`), caused by recording-session drift relative to those speakers' reference clips.

| Failure mode | Dataset & POI | File (`member` / `video_id`) | Generator / Attack | `sv_cos` | `sv_z` | `P(fake)` | Outcome |
|---|---|---|---|---|---|---|---|
| **Anti-spoofing & SV miss** (high-fidelity TTS) | DeepSpeak (285) | `memo/memo-15908-15936-speechify.mp4` | MEMO + Speechify (`avatar+tts`) | 0.959 | −1.30 | 0.007 | Caught by visual stages |
| **Anti-spoofing & SV miss** (high-fidelity TTS) | DeepSpeak (290) | `diff2lip/diff2lip-10996-10987-elevenlabs.mp4` | Diff2Lip + ElevenLabs (`lipsync+tts`) | 0.946 | −0.11 | 0.022 | Caught by visual stages |
| **Anti-spoofing & SV miss** (POI 229 variance) | DeepSpeak (229) | `diff2lip/diff2lip-12334-12319-elevenlabs.mp4` | Diff2Lip + ElevenLabs (`lipsync+tts`) | 0.951 | −0.12 | 0.013 | **Missed by all 4 stages** |
| **Anti-spoofing & SV miss** (POI 229 variance) | DeepSpeak (229) | `memo/memo-12325-12317-playht.mp4` | MEMO + PlayHT (`avatar+tts`) | 0.923 | −1.29 | 0.478 | **Missed by all 4 stages** |
| **Anti-spoofing miss** (legacy RTVC outlier) | FakeAVCeleb (`id00398`) | `RealVideo-FakeAudio/.../id00398/00016_fake.mp4` | RTVC (`rvfa`) | 0.843 | −2.07 | 0.213 | Caught by visual stages |
| **SV miss on voice swap** (timbre collision) | DeepSpeak (261) | `261-12378__voice_254-14715` | Donor POI 254 (`swap_closest`) | 0.910 | +0.92 | 0.019 | **Missed by all 4 stages** |
| **SV miss on voice swap** (timbre collision) | FakeAVCeleb (`id00103`) | `RealVideo-RealAudio__...__id00103__00241__voice_...__id00032__00028` | Donor `id00032` (`swap_closest`) | 0.917 | −0.29 | 0.005 | **Missed by all 4 stages** |
| **Anti-spoofing false alarm** (re-encoded audio) | DeepSpeak (261) | `facefusion/facefusion-12408-11857.mp4` | FaceFusion (`faceswap`, real audio) | 0.873 | −1.75 | 0.974 | Flagged as fake (visual fake) |
| **Anti-spoofing false alarm** (clean real clip) | DeepSpeak (232) | `real/232-16155.mp4` | Genuine (`real`) | 0.933 | −0.49 | 0.928 | **False alarm** (in standalone AS) |
| **SV false alarm** (session mismatch) | DeepSpeak (249) | `real/249-9574.mp4` | Genuine (`real`) | 0.781 | −7.75 | 0.053 | **False alarm** (in cascade) |

### 5.3 Remaining fakes passing all four stages (37 / 742 videos)

Across the original 520-video subset, **15 fakes** pass all four detectors (12 on DeepSpeak and 3 on FakeAVCeleb), and adding the 222 synthetic voice swaps brings that total to **37** (32 on DeepSpeak and 5 on FakeAVCeleb). All 12 standard DeepSpeak misses come from poorly enrolled POI 229, while the remaining misses come from `swap_closest` pairs with overlapping vocal timbres (`sv_z ≥ −3`) and the three low-resolution FakeAVCeleb Wav2Lip clips with genuine audio.

| Dataset | Attack | Fakes passing all 4 stages | Modality / primary failure mode |
|---|---|---|---|
| DeepSpeak | `avatar` | 4 | Real audio; all from high-variance POI 229 |
| DeepSpeak | `lipsync` | 2 | Real audio; all from high-variance POI 229 |
| DeepSpeak | `avatar+tts` | 1 | High-fidelity TTS ($P < 0.539$) + POI 229 z-score compression |
| DeepSpeak | `lipsync+tts` | 5 | High-fidelity TTS ($P < 0.539$) + POI 229 z-score compression |
| DeepSpeak | `swap_closest` | 19 | Genuine donor speech ($P < 0.539$) + close timbre (`sv_z ≥ −3`) |
| DeepSpeak | `swap_random` | 1 | Genuine donor speech ($P < 0.539$) + high-variance POI 229 (`sv_z ≥ −3`) |
| FakeAVCeleb | `lipsync` | 3 | Genuine POI audio (`rvfa`-inverse) + subtle low-res Wav2Lip |
| FakeAVCeleb | `swap_closest` | 2 | Genuine donor speech ($P < 0.539$) + close timbre (`sv_z ≥ −3`) |

## 6. Summary

Running end to end with frozen models and without fitting on the test datasets (aside from MOTIF's thresholds), the four-stage cascade achieves **488/520 correct predictions** (balanced accuracy 0.908 on DeepSpeak and 0.858 on FakeAVCeleb) in **70 minutes** on a single T4 GPU. The visual and audio branches complement each other across datasets: visual detectors drive accuracy on DeepSpeak, while speaker verification and anti-spoofing handle FakeAVCeleb and voice-swap attacks at negligible compute cost. Although combining four independent thresholds under an OR rule introduces extra false alarms on DeepSpeak compared to MOTIF alone, nearly all remaining errors trace back to enrollment reference quality rather than model limitations, specifically the wide reference variance of POI 229, the absence of spontaneous speech in DeepSpeak references, and cross-session drift in FakeAVCeleb's VoxCeleb2 references. Addressing these issues requires richer multi-session enrollment with varied speaking styles, an automated leave-one-out variance check at enrollment time, and fully external threshold validation as provided by the full-manifest run.