# Frozen anti-spoofing WavLM-Base+ on the MOTIF subset: external training, audio evaluation, and pipeline impact

> **Run:** `wavlm_train_external.ipynb` (external training) + `wavlm_eval_subset.ipynb` (frozen evaluation on Kaggle T4, 13 s for 520 clips).
> **Data:** External training and validation use balanced clips from **ASVspoof 5** and **In-the-Wild** (up to 4,000 bona fide + 4,000 spoof per source) with Opus augmentation and zero overlap with test identities or datasets. Evaluation covers the **520 test videos** of the MOTIF failure-analysis subset across 27 identities—DeepSpeak (12 identities, 96 genuine, 245 fake, of which 83 have fake audio) and FakeAVCeleb (15 identities, 15 genuine, 164 fake, of which 90 have fake audio)—plus a synthetic **voice-swap** stress test (192 DeepSpeak swaps and 30 FakeAVCeleb swaps pairing genuine POI video with another real speaker's audio).
> **Outputs:** `wavlm_eval.zip` (`subset_scores.csv`, `pipeline_summary.csv`, `pipeline_scores.csv`).

## 1. Model and training setup

This model replaces the earlier baseline, which was trained directly on the small test subset using 3-fold cross-validation. Because there wasn't enough data, that older model struggled to make confident decisions yielding ambiguous probabilities centered near 0.5 and misclassifying roughly 45% of authentic audio clips as spoofed. Instead of fitting on the target datasets, we freeze the `microsoft/wavlm-base-plus` backbone and adapt its upper transformer layers via LoRA, to make the model able to detect subtle synthetic artifacts while keeping its core speech knowledge frozen, preventing overfitting and keeping training lightweight. Training is performed solely on external corpora—ASVspoof 5 and In-the-Wild augmented with Opus codec compression and the decision threshold is fixed a priori at **P(fake) ≥ 0.539**, corresponding to the Equal Error Rate (EER) operating point on the external validation set without touching any test data.

| Component | Configuration |
|---|---|
| Backbone | `microsoft/wavlm-base-plus` (frozen base weights) |
| Adaptation | LoRA on linear layers (`LORA_FIX = True`, updating the effective weight properly during forward pass) |
| Training sources | External only: ASVspoof 5 + In-the-Wild (with Opus codec augmentation) |
| Decision threshold | **P(fake) ≥ 0.539**, fixed a priori at the EER operating point on the external validation set (no test data used) |

## 2. Audio-only results on the 520-clip subset

The audio detector standalone is evaluated against `label_audio` measuring its ability to separate genuine (authentic) human speech from synthetic TTS voices, independently of whether the visual track is manipulated.

### 2.1 Frozen external model vs old 3-fold CV

| Dataset | Model | Audio AUC | Genuine audio flagged | Fake audio caught | Threshold |
|---|---|---|---|---|---|
| DeepSpeak | **External, frozen** | 0.780 | **11 / 258 (4.3%)** | 36 / 83 (43.4%) | 0.539 |
| DeepSpeak | Old 3-fold CV | 0.849 | 98 / 258 (38.0%) | 71 / 83 (85.5%) | 0.500 |
| FakeAVCeleb | **External, frozen** | **0.999** | **0 / 89 (0.0%)** | **77 / 90 (85.6%)** | 0.539 |
| FakeAVCeleb | Old 3-fold CV | 0.898 | 34 / 89 (38.2%) | 87 / 90 (96.7%) | 0.500 |

Moving from internal cross-validation to external training effectively eliminates the false-alarm problem on genuine speech, decreasing false positives from 38.0% down to **4.3%** on **DeepSpeak** (11/258) and from 38.2% down to **0.0%** on FakeAVCeleb (0/89). On **FakeAVCeleb**, the frozen external model achieves near-perfect separation with an **AUC of 0.999**, catching 77 of 90 synthetic tracks with zero false alarms. On **DeepSpeak**, separation is harder—reaching an AUC of **0.780** and catching 43.4% (36/83) of fake tracks at the fixed 0.539 threshold, because **DeepSpeak** uses modern commercial zero-shot Text-to-Speech engines (ElevenLabs, Speechify, PlayHT) whose acoustic artifacts are far subtler than those found in ASVspoof 5 or In-the-Wild.

### 2.2 Score breakdown by attack type

| Dataset | Attack | Audio label | Count | Median P(fake) | Flagged rate (≥ 0.539) |
|---|---|---|---|---|---|
| DeepSpeak | `real` | real | 96 | 0.03 | 0.03 |
| DeepSpeak | `avatar` | real | 100 | 0.02 | 0.03 |
| DeepSpeak | `faceswap` | real | 37 | 0.03 | 0.08 |
| DeepSpeak | `lipsync` | real | 25 | 0.04 | 0.08 |
| DeepSpeak | `avatar+tts` | fake | 33 | 0.23 | 0.39 |
| DeepSpeak | `lipsync+tts` | fake | 50 | 0.35 | 0.46 |
| FakeAVCeleb | `real` | real | 15 | 0.01 | 0.00 |
| FakeAVCeleb | `faceswap` | real | 44 | 0.01 | 0.00 |
| FakeAVCeleb | `lipsync` | real | 30 | 0.01 | 0.00 |
| FakeAVCeleb | `faceswap+lipsync+tts` | fake | 45 | 0.92 | 0.78 |
| FakeAVCeleb | `lipsync+tts` | fake | 30 | 0.96 | 0.93 |
| FakeAVCeleb | `rvfa` | fake | 15 | 0.96 | 0.93 |

Across both datasets, every real-audio category stays tightly anchored near a median probability of **0.01–0.04**. On FakeAVCeleb, `lipsync+tts` and `rvfa` (real video paired with fake audio) reach a median $P(\text{fake})$ of **0.96** with 93% recall, while `faceswap+lipsync+tts` reaches a median of **0.92** with 78% recall. On DeepSpeak, `avatar+tts` and `lipsync+tts` shift clearly upward relative to genuine speech—reaching medians of **0.23** and **0.35** compared to 0.03 on real clips, yet more than half of these commercial TTS samples remain below the 0.539 validation cutoff.

## 3. Pipeline integration (OR cascade)

To evaluate system-level impact, we combine the visual and audio branches in an OR cascade using fixed operating thresholds (`CUPID z < −3`, `SV z < −3`, `MOTIF z ≤ −1.59` on DeepSpeak and `≤ −0.22` on FakeAVCeleb, and `anti-spoofing P ≥ 0.539` for the external model or `0.500` for the old CV baseline).

### 3.1 Original 520-video subset

| Dataset | Pipeline | Missed fakes | False alarms | Balanced accuracy |
|---|---|---|---|---|
| DeepSpeak | `CUPID -> MOTIF` | 13 / 245 | 9 / 96 | 0.927 |
| DeepSpeak | `CUPID -> MOTIF -> SV` | 13 / 245 | 11 / 96 | 0.916 |
| DeepSpeak | `CUPID -> MOTIF -> anti-spoofing (external)` | 12 / 245 | 12 / 96 | 0.913 |
| DeepSpeak | **`CUPID -> MOTIF -> SV -> anti-spoofing (external)`** | **12 / 245** | **14 / 96** | **0.903** |
| DeepSpeak | `CUPID -> MOTIF -> SV -> anti-spoofing (old CV, 0.5)` | 5 / 245 | 46 / 96 | 0.750 |
| FakeAVCeleb | `CUPID -> MOTIF` | 49 / 164 | 4 / 15 | 0.717 |
| FakeAVCeleb | `CUPID -> MOTIF -> SV` | 10 / 164 | 4 / 15 | 0.836 |
| FakeAVCeleb | `CUPID -> MOTIF -> anti-spoofing (external)` | 24 / 164 | 4 / 15 | 0.793 |
| FakeAVCeleb | **`CUPID -> MOTIF -> SV -> anti-spoofing (external)`** | **3 / 164** | **4 / 15** | **0.858** |
| FakeAVCeleb | `CUPID -> MOTIF -> SV -> anti-spoofing (old CV, 0.5)` | 3 / 164 | 11 / 15 | 0.624 |

### 3.2 Subset + voice-swap stress test (742 videos)

| Dataset | Pipeline | Missed fakes | False alarms | Balanced accuracy | Swaps caught |
|---|---|---|---|---|---|
| DeepSpeak | `CUPID -> MOTIF` | 187 / 437 | 9 / 96 | 0.739 | 18 / 192 |
| DeepSpeak | `CUPID -> MOTIF -> SV` | 33 / 437 | 11 / 96 | 0.905 | 172 / 192 |
| DeepSpeak | `CUPID -> MOTIF -> anti-spoofing (external)` | 183 / 437 | 12 / 96 | 0.728 | 21 / 192 |
| DeepSpeak | **`CUPID -> MOTIF -> SV -> anti-spoofing (external)`** | **32 / 437** | **14 / 96** | **0.890** | **172 / 192** |
| DeepSpeak | `CUPID -> MOTIF -> SV -> anti-spoofing (old CV, 0.5)` | 20 / 437 | 46 / 96 | 0.738 | 177 / 192 |
| FakeAVCeleb | `CUPID -> MOTIF` | 71 / 194 | 4 / 15 | 0.684 | 8 / 30 |
| FakeAVCeleb | `CUPID -> MOTIF -> SV` | 12 / 194 | 4 / 15 | 0.836 | 28 / 30 |
| FakeAVCeleb | `CUPID -> MOTIF -> anti-spoofing (external)` | 46 / 194 | 4 / 15 | 0.748 | 8 / 30 |
| FakeAVCeleb | **`CUPID -> MOTIF -> SV -> anti-spoofing (external)`** | **5 / 194** | **4 / 15** | **0.854** | **28 / 30** |
| FakeAVCeleb | `CUPID -> MOTIF -> SV -> anti-spoofing (old CV, 0.5)` | 3 / 194 | 11 / 15 | 0.626 | 30 / 30 |

Inside the full cascade, frozen anti-spoofing proves directly complementary to speaker verification on FakeAVCeleb: adding it after `CUPID -> MOTIF -> SV` cuts missed fakes from **10/164 down to 3/164** on the standard subset (and from **12/194 to 5/194** when voice swaps are included) with **zero additional false alarms**, lifting balanced accuracy from 0.836 to **0.858**. It specifically catches synthetic voices whose cloned timbre sits close enough to the target speaker to pass speaker verification. Compared to the old cross-validation baseline, the frozen external model delivers a dramatic stability gain, raising four-stage balanced accuracy from 0.750 to **0.903** on DeepSpeak and from 0.624 to **0.858** on FakeAVCeleb by preventing the false-alarm explosion on genuine clips (46/96 → 14/96 on DeepSpeak; 11/15 → 4/15 on FakeAVCeleb). Finally, on the voice-swap stress test, anti-spoofing flags only 11% (21/192) of DeepSpeak swaps and 27% (8/30) of FakeAVCeleb swaps by design, because those tracks contain genuine human speech from another identity, a threat properly handled by speaker verification (172/192 and 28/30 caught).

## 4. Failure analysis: where and why audio models fail

While combining frozen anti-spoofing with speaker verification (`wavlm-base-plus-sv`) achieves strong overall performance, each audio detector exhibits distinct, complementary blind spots across attack types. Understanding these failures requires separating the two tasks: speaker verification checks *who* is speaking against the target identity's reference clips, whereas anti-spoofing checks *how* the waveform was generated, regardless of speaker identity.

### 4.1 Standalone speaker verification (`wavlm-base-plus-sv`)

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

### 4.2 Root causes of WavLM failures and concrete examples

The intensive failure mode in the evaluation occurs on DeepSpeak's synthetic speech attacks (`avatar+tts` and `lipsync+tts`), where both audio detectors fail simultaneously on most clips. On the anti-spoofing side, the frozen WavLM detector misses 47 of the 83 synthetic tracks (56.6%), assigning median probabilities of just 0.23 on `avatar+tts` and 0.35 on `lipsync+tts`, well below the 0.539 validation threshold. Unlike FakeAVCeleb—whose legacy RTVC synthesizer leaves spectral and vocoder artifacts that push median $P(\text{fake})$ to 0.92–0.96. DeepSpeak relies on modern commercial zero-shot TTS engines (ElevenLabs, Speechify, and PlayHT). Because the model was trained exclusively on ASVspoof 5 and In-the-Wild, these cleaner commercial waveforms lack the out-of-distribution synthesis traces the classifier learned to flag. At the same time, speaker verification misses 72 of those same 83 DeepSpeak TTS clips (86.7% overall: 87.9% of `avatar+tts` and 86.0% of `lipsync+tts`). While FakeAVCeleb's RTVC degrades vocal timbre enough to drop cosine similarity to 0.742–0.858 and trigger strong negative z-scores (median `sv_z` from −3.87 to −12.18), commercial cloning in DeepSpeak reproduces the target speaker's embedding almost identically to genuine speech. Across DeepSpeak TTS attacks, median cosine similarity stays at 0.933–0.936 compared to 0.947 on real clips, keeping `sv_z` around −0.65 to −0.91. In practice, clips such as `memo/memo-9576-9580-speechify.mp4` (`sv_cos = 0.943`, `sv_z = +1.33`, $P(\text{fake}) = 0.017$) and `diff2lip/diff2lip-10996-10987-elevenlabs.mp4` (`sv_cos = 0.946`, `sv_z = −0.11`, $P(\text{fake}) = 0.022$) sound indistinguishable from the genuine POI to both WavLM branches and are only caught later by the visual detectors.

A second apparent contradiction in the tables arises from attacks where the audio waveform is genuine human speech, but belongs to the wrong person. In the synthetic voice-swap stress test (`swap_closest` and `swap_random`), anti-spoofing flags only 21 of 192 DeepSpeak swaps (10.9%) and 8 of 30 FakeAVCeleb swaps (26.7%). This behavior is expected by design: the donor audio is a real human recording without synthetic artifacts, so anti-spoofing rightly scores it as bona fide speech (for instance, `261-12378__voice_254-14715` receives $P(\text{fake}) = 0.019$), leaving identity verification to catch the mismatch. Conversely, on `faceswap` and `lipsync` clips labeled as having real audio (`label_audio = real`), speaker verification flags 81.1% of DeepSpeak `faceswap` clips and 79.5%–83.3% of FakeAVCeleb `faceswap` and `lipsync` clips. In source-driven video swaps, the dataset retains the *source actor's* genuine voice rather than the target POI's voice: the waveform is non-synthetic for anti-spoofing, yet `sv_z` drops sharply (such as `facefusion/facefusion-12340-10153.mp4` at `sv_z = −24.22` and `facefusion/facefusion-9572-9486.mp4` at `sv_z = −17.34`) because the voice does not match the face shown on screen.

Even when a voice swap or synthetic clip alters the speaker embedding, speaker verification fails whenever the target POI's reference set has wide internal variance or when an impostor's natural timbre sits close to the target. Every single DeepSpeak fake that escaped all four stages on the original 520 videos of the subset (12 of 12, including 6 TTS clips) belongs to **POI 229**, whose 10 short read references exhibit $10\times$ higher leave-one-out variance than the dataset median. That inflated standard deviation compresses `sv_z` (as well as `cupid_z` and `motif_z`) back toward zero: on `diff2lip/diff2lip-12334-12319-elevenlabs.mp4` (`sv_cos = 0.951`, `sv_z = −0.12`, $P = 0.013$) and `latentsync/latentsync-12316-12313-speechify.mp4` (`sv_z = −2.44`, $P = 0.053$), the z-score never crosses the −3.0 rejection boundary. Similarly, in the `swap_closest` stress test, pairing a target with its nearest vocal neighbor in the dataset produces high cosine similarity despite a true identity change, allowing 20 of 96 DeepSpeak swaps and 4 of 15 FakeAVCeleb swaps to pass SV—such as `261-12378__voice_254-14715` (`sv_cos = 0.910`, `sv_z = +0.92`) and `RealVideo-RealAudio__Asian (South)__men__id00103__00241__voice_RealVideo-RealAudio__Asian (South)__men__id00032__00028` (`sv_cos = 0.917`, `sv_z = −0.29`).

On the genuine side, audio false alarms are rare but reveal two clear sensitivities. Frozen anti-spoofing triggers 11 false positives across 258 real-audio clips on DeepSpeak (4.3%) and zero on FakeAVCeleb, appearing both on untouched recordings like `real/232-16155.mp4` ($P = 0.928$) and `real/227-12488.mp4` ($P = 0.833$), and slightly more often (8% vs. 3%) on visual-only manipulations such as `facefusion/facefusion-12408-11857.mp4` ($P = 0.974$) and `diff2lip/diff2lip-16155-16139-real.mp4` ($P = 0.871$), where video re-encoding likely introduces subtle audio compression artifacts. Speaker verification produces only two false alarms on genuine `real` clips—`real/249-9574.mp4` (`sv_cos = 0.781`, `sv_z = −7.75`) and `real/254-14729.mp4` (`sv_cos = 0.877`, `sv_z = −3.53`), caused by recording-session drift relative to those speakers' reference clips.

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

### 4.3 Remaining fakes passing all four stages

On the 520-video subset, **15 fakes** pass all four detectors (12 DeepSpeak, 3 FakeAVCeleb); adding the 222 voice swaps brings the total to **37** (32 DeepSpeak, 5 FakeAVCeleb). Every single DeepSpeak miss on the original 520 subset (12/12, including the 6 TTS fakes) belongs to **POI 229**, whose 10 short read references have $10\times$ wider leave-one-out variance than the dataset median, compressing z-scores across all reference-calibrated detectors while the TTS audio falls below the 0.539 anti-spoofing threshold. The remaining misses come from `swap_closest` pairs whose donor voice naturally overlaps the target speaker's embedding cluster (`sv_z ≥ −3`) and three low-resolution FakeAVCeleb Wav2Lip clips with genuine POI audio (`id00032`, `id00184`, `id00618`).

| Dataset | Attack | Fakes passing all 4 stages | Modality / primary cause |
|---|---|---|---|
| DeepSpeak | `avatar` | 4 | Real audio; all from poorly enrolled POI 229 |
| DeepSpeak | `lipsync` | 2 | Real audio; all from POI 229 |
| DeepSpeak | `avatar+tts` | 1 | High-quality TTS; POI 229 |
| DeepSpeak | `lipsync+tts` | 5 | High-quality TTS; POI 229 |
| DeepSpeak | `swap_closest` | 19 | Real audio from closest-voice donor (`sv_z ≥ −3`) |
| DeepSpeak | `swap_random` | 1 | Real audio from random donor (`sv_z ≥ −3`) |
| FakeAVCeleb | `lipsync` | 3 | Real audio (`FakeVideo-RealAudio`); low-res Wav2Lip |
| FakeAVCeleb | `swap_closest` | 2 | Real audio from closest-voice donor (`sv_z ≥ −3`) |

## 5. Summary

Training `WavLM-Base+` with LoRA once on external data (ASVspoof 5 and In-the-Wild) and fixing the decision threshold on external validation (`P ≥ 0.539`) resolves the false-alarm instability of the earlier internal cross-validation baseline, lowering genuine-audio false positives from ~38% down to 4.3% on DeepSpeak and 0.0% on FakeAVCeleb. Evaluated standalone, the anti-spoofing module achieves an **AUC of 0.999** on FakeAVCeleb (catching 77/90 synthetic tracks with 0/89 false alarms) and **0.780** on DeepSpeak (catching 36/83 tracks with 11/258 false alarms). Inside the four-stage cascade, it proves critical on FakeAVCeleb by cutting missed fakes from 10 down to 3 (lifting balanced accuracy to **0.858**) with zero added false alarms, while maintaining DeepSpeak balanced accuracy at **0.903** on the original subset and **0.890** under the voice-swap stress test. Remaining audio blind spots concentrate on modern zero-shot commercial TTS (ElevenLabs, Speechify, PlayHT) that preserves both waveform naturalness and speaker timbre, voice swaps between vocally similar donors, and poorly enrolled identities such as POI 229 whose wide reference variance compresses z-score calibration.