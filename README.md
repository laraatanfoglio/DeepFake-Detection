# DeepFake Detection in VideoConference — Trends and Application for Computer Vision Exam

**Area:** T1, Multimedia Forensics (deepfake detection, AI-generated media identification)  
**Starting point assigned:** Affatato, Mandelli, Cannas, Bestagini, Tubaro, *CUPID*, arXiv 2026 (submitted to IEEE)

---

## 1. Context & Theoretical Background

Deepfakes targeting a specific individual (a *Person-of-Interest*, **POI**: politician, executive, public figure) enable impersonation, disinformation, and real-time fraud during live videoconferences. Because a POI is typically well documented, forensic detectors can leverage genuine reference footage of that person rather than relying solely on generic artifact classifiers trained on known manipulation generators.

Two main paradigms exist for POI-based deepfake detection:
1. **POI-Specific Training:** A dedicated model is trained from scratch or fine-tuned per individual. This requires large amounts of target footage and does not scale to new identities at inference time.
2. **General Identity Representation + Reference Set (Zero-Shot Enrollment):** A single encoder is trained on pristine videos of many subjects to learn soft-biometric identity representations. At inference, a POI is enrolled using only a few genuine reference videos, and test queries are scored via embedding similarity against the reference set. **CUPID** and **MOTIF** belong to this family, alongside *ID-Reveal* and *POI-Forensics*.

### Project Objectives & Gaps Addressed
Starting from **CUPID** as baseline, this project addresses four key limitations in real-world videoconferencing forensics:
1. **Temporal Modeling (Gap 1):** Extend single-frame spatial analysis (**CUPID**) with spatio-temporal modeling of facial expression and lip motion (**MOTIF**).
2. **Audio-Visual Multimodality (Gap 2):** Integrate a speech anti-spoofing branch (**WavLM-Base+**) to detect synthetic/cloned voices (TTS/VC) that bypass visual-only detectors.
3. **Cross-Dataset Generalization & Beyond-POI Evaluation (Gap 3):** Benchmark consistently across two distinct multimodal datasets (**FakeAVCeleb** + **VoxCeleb2** enrollment, and **DeepSpeak v2**) under both **POI-level** and **Dataset-level** protocols.
4. **Videoconferencing Stream Degradation (Gap 4):** Evaluate robustness under real-time communication (**RTC / WebRTC**) compression pipelines (**H.264**, **VP8**, and **Opus**).

---

## 2. Proposed Multimodal Deepfake Detection Architecture

![Proposed Multimodal Deepfake Detection Framework](assets/architecture.png)

> *(Upload your architecture diagram to `assets/architecture.png` in the repository root. Below is also a native GitHub Mermaid diagram mirroring the exact pipeline.)*

```mermaid
flowchart TD
    RTC["Received RTC Stream (WebRTC: H.264 / VP8 + Opus)"] --> VID["VIDEO"]
    RTC --> AUD["AUDIO"]

    VID --> VF["Video Frames"]
    VF --> 3DMM["Shared 3DMM Preprocessing"]

    3DMM --> CUPID["CUPID<br/>(UV Texture Maps)"]
    3DMM --> MOTIF_M["MOTIF — Mouth Branch<br/>(3D Lip Vertices)"]
    3DMM --> MOTIF_E["MOTIF — Expression Branch<br/>(3DMM Coefficients)"]

    CUPID --> S_CUPID["Appearance Score (S_CUPID)"]
    MOTIF_M --> S_MOUTH["Lip Motion Score (S_mouth)"]
    MOTIF_E --> S_EXP["Expression Dynamics Score (S_expression)"]

    AUD --> AS["Audio Signal (16 kHz Mono)"]
    AS --> WAVLM["WavLM Base+<br/>(Pretrained Speech Encoder)"]
    WAVLM --> CLS["Weighted Layer Sum + ASP + Classifier"]
    CLS --> S_AUD["Audio Authenticity Score (S_audio)"]

    S_CUPID --> CAL["Score Calibration (Z-Score Standardization)"]
    S_MOUTH --> CAL
    S_EXP --> CAL
    S_AUD --> CAL

    CAL --> FUS["Weighted Late Fusion<br/>S = w1·S_CUPID + w2·S_mouth + w3·S_expression + w4·S_audio"]
    FUS --> DEC["Authenticity Decision: REAL / FAKE"]
```

### Architectural Components & Theory

1. **Received RTC Stream Ingestion:**
   Incoming videoconference streams are demultiplexed into raw RGB video frames and 16 kHz mono PCM audio waveforms, accounting for lossy real-time codec artifacts (blockiness, quantization noise, and bandwidth-limited speech).
2. **Shared 3D Morphable Model (3DMM) Preprocessing:**
   A parametric 3DMM is fitted to each detected face to disentangle **3D facial geometry**, **head pose**, **expression coefficients**, and **canonical skin appearance**. This canonicalization removes pose nuisance factors and provides aligned representations for both static appearance and dynamic motion branches.
3. **Visual Appearance Branch — CUPID ($S_{\text{CUPID}}$):**
   * *Theory:* Each frame is unwrapped into a **2D UV texture map**, where every anatomical landmark (eyes, nose, skin pores, mouth contour) occupies fixed spatial coordinates regardless of pose or expression. A **Masked Autoencoder (ViT)** trained exclusively on pristine UV maps (VoxCeleb2) with reconstruction, perceptual, and multi-layer identity-contrastive losses extracts soft-biometric embeddings.
   * *Scoring:* A test video ($10$ uniform frames) is compared against $10$ enrolled reference videos ($10$ frames each) via maximum cosine similarity (`fake_score = -score_S`).
4. **Visual Spatio-Temporal Branches — MOTIF ($S_{\text{mouth}}, S_{\text{expression}}$):**
   * *Theory:* Single-frame detectors miss temporal inconsistencies such as unnatural micro-expressions, identity drift across frames, or audio-visual lip-sync anomalies. **MOTIF** models temporal sequences ($90$ frames $\approx 3.6\text{s}$ at $25\text{ fps}$) across two specialized branches:
     * **Mouth Branch ($S_{\text{mouth}}$):** Tracks **3D lip vertices** over time to capture fine-grained articulation and co-articulation dynamics.
     * **Expression / Global Branch ($S_{\text{expression}}$):** Models **3DMM expression and global facial coefficients** across temporal windows ($L=75$) to detect holistic facial motion anomalies.
5. **Audio Anti-Spoofing Branch — WavLM-Base+ ($S_{\text{audio}}$):**
   * *Theory:* Synthetic speech and voice conversion leave subtle spectral and phase artifacts across different acoustic abstraction levels. We use a frozen `microsoft/wavlm-base-plus` self-supervised speech encoder ($13$ hidden states: initial feature projection + $12$ transformer layers), followed by a learnable **Weighted Layer Sum**, **Attentive Statistics Pooling (ASP)** (computing attention-weighted temporal mean and standard deviation, yielding a $1536$-D utterance vector), and a regularized linear anti-spoofing head.
6. **Score Calibration & Weighted Late Fusion ($S$):**
   * *Theory:* Because visual cosine distances and raw audio logits operate on incompatible numerical scales, each branch score $S_k$ is standardized via **Z-score calibration** ($\tilde{S}_k = \frac{S_k - \mu_k}{\sigma_k}$) fitted strictly on enrollment/training subjects to prevent test-set leakage. Calibrated scores are combined linearly:
     $$S_{\text{multimodal}} = w_1 \tilde{S}_{\text{CUPID}} + w_2 \tilde{S}_{\text{mouth}} + w_3 \tilde{S}_{\text{expression}} + w_4 \tilde{S}_{\text{audio}}$$
     producing the final **REAL / FAKE** authenticity decision.

---

## 3. Repository Structure

```text
DeepFake-Detection/
├── assets/
│   └── architecture.png                      # Proposed multimodal framework diagram
├── CUPID_project/
│   ├── CUPID/                                # Official CUPID 3DMM + UV-ViT implementation
│   ├── demo/                                 # Single-POI demo scripts & visualizations
│   └── eval_results/                         # Stored CUPID evaluation outputs
├── MOTIF_project/
│   ├── MOTIF/                                # Spatio-temporal 3DMM Global & Mouth branches
│   └── eval_results/                         # Stored MOTIF evaluation outputs
├── results/                                  # Cross-dataset benchmark CSVs & summaries
├── DeepFake_Detection_VideoConference.ipynb  # End-to-end Google Colab pipeline
└── README.md
```

---

## 4. End-to-End Implementation Pipeline

### Step 1: Environment Setup & Module Registration
- Clones `laraatanfoglio/DeepFake-Detection` alongside upstream dependencies (`polimi-ispl/CUPID`, `MOTIF`, `NVlabs/nvdiffrast`, `ffmpeg`, `PyAV`, `timm`, `kornia`, `transformers`).
- Registers both `cupid` and `motif` packages in `sys.path` for unified execution without external Google Drive dependencies.

### Step 2: Dataset Acquisition & Preprocessing (Hugging Face)
- **FakeAVCeleb v1.2:** Audio-visual deepfake benchmark covering real and manipulated combinations (`RealVideo-RealAudio`, `FakeVideo-RealAudio`, `RealVideo-FakeAudio`, `FakeVideo-FakeAudio`).
- **VoxCeleb2 (`blueskyheaven/voxceleb2-mp4-binary`):** Streamed and filtered by matching speaker IDs (`idXXXXX`) to provide pristine, out-of-dataset enrollment videos ($25$ videos/speaker) for FakeAVCeleb POIs.
- **DeepSpeak v2 (`faridlab/deepspeak_v2`):** Downloaded via shard filtering (`annotations-real.csv`, `annotations-fake.csv`) to pair manipulated target identities with their genuine reference recordings.

### Step 3: Standardized Evaluation Manifests (`JSON`)
- Builds `fakeavceleb_paper.json` and `deepspeak_paper.json` enforcing strict reference-query disjointness: every query sample (`label=0` Real, `label=1` Fake) is paired with `10` pristine enrollment videos (`refs`) of the target identity.

### Step 4: Visual Baseline Inference (`CUPID`)
- Extracts reference UV-ViT embeddings once per POI (`pipe.extract_reference_set`) and computes frame-level similarity scores across all test queries.
- Evaluates performance under two protocols:
  - **POI-level:** Metrics (AUC, Balanced Accuracy, Accuracy) computed per identity and averaged across all POIs.
  - **Dataset-level:** Metrics computed globally across all samples using a single operating threshold.

### Step 5: Spatio-Temporal Visual Inference (`MOTIF`)
- Accelerates frame decoding and resizing (`TARGET_MAX_WIDTH = 640`, up to `90` frames) directly inside `PyAV` (`libswscale`) and caches extracted Global and Mouth embeddings locally in `.npz` format (`MD5`-keyed) to avoid redundant 3DMM extraction.
- Enrolls each POI via `MotifReferenceSet.enroll` and outputs calibrated `S_mouth`, `S_expression`, and fused visual scores.

### Step 6: Audio Anti-Spoofing & 4-Branch Late Fusion (`WavLM-Base+`)
- Extracts 16 kHz mono audio waveforms via `ffmpeg` (`MAX_AUDIO_SECONDS = 6`).
- Enforces a **POI-disjoint split** (`60%` subjects for training the WavLM classification head and fitting Z-score calibration statistics; `40%` unseen subjects for testing).
- Trains the `WavLMAntiSpoofing` head with `AdamW`, mixed-precision (`fp16`), and class-imbalance-aware `BCEWithLogitsLoss`, then fuses all four calibrated branches ($S_{\text{CUPID}}, S_{\text{mouth}}, S_{\text{expression}}, S_{\text{audio}}$) into a unified multimodal prediction.

### Step 7: Cross-Dataset Benchmark & Ablation Summary
- Aggregates all single-branch, visual-only 3-branch ablation, and full 4-branch multimodal results into unified CSV tables (`final_4branch_benchmark.csv`) across both **FakeAVCeleb** and **DeepSpeak v2**.

---

## 5. References

- **CUPID:** Affatato et al., *CUPID: Contrastive UV-based Person-of-Interest Deepfake Detection*, arXiv 2026 (submitted to IEEE).
- **MOTIF:** Spatio-temporal 3DMM facial & lip motion modeling for POI deepfake detection.
- **WavLM:** Chen et al., *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*, IEEE JSTSP 2022.
- **FakeAVCeleb:** Khalid et al., *FakeAVCeleb: A Novel Audio-Video Multimodal Deepfake Dataset*, NeurIPS Datasets & Benchmarks 2021.
- **DeepSpeak v2:** Farid Lab, *DeepSpeak v2 Dataset*, Hugging Face (`faridlab/deepspeak_v2`).