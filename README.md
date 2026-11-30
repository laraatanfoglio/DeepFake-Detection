# DeepFake Detection in VideoConference — Trends and Application for Computer Vision Exam

**Area:** T1, Multimedia Forensics (deepfake detection, AI-generated media identification)  
**Starting point assigned:** Affatato, Mandelli, Cannas, Bestagini, Tubaro, *CUPID*, arXiv 2026 (submitted to IEEE)

---

## 1. Context

Deepfakes targeting a specific person (a *Person-of-Interest*, POI: politician, celebrity, executive) enable disinformation and fraud, including real cases in video calls. Because a POI is usually well documented, a detector can be built around genuine footage of that person.

Two families of POI detectors exist:
1. **POI-specific training:** one model per person, which needs a lot of footage of that person.
2. **General identity representation + reference set:** the encoder is trained on real videos of many subjects; the POI is enrolled only at inference with a few pristine videos, and a test video is scored by its similarity to them. **CUPID** and **MOTIF** belong to this family, together with ID-Reveal and POI-Forensics.

## 2. Project Objectives & Gaps Addressed

1. Exploit **temporal information** beyond single-frame analysis (comparing frame-based **CUPID** with spatio-temporal **MOTIF**).
2. Combine visual detection with **fake audio detection** (**WavLM-Base+** anti-spoofing head + Z-score calibrated Late Fusion).
3. Benchmark consistently across two multimodal deepfake datasets (**FakeAVCeleb** + **VoxCeleb2** enrollment, and **DeepSpeak v2**).

## 3. Pipeline Architecture

1. **Repository & Environment Setup:** Clone the git `laraatanfoglio/DeepFake-Detection` (containing both `CUPID_project` and `MOTIF_project`) and install system/Python dependencies once.
2. **Dataset Acquisition & Protocol JSON Generation:** Download FakeAVCeleb, matched VoxCeleb2 enrollment videos, and DeepSpeak v2 from Hugging Face, then build standardized evaluation manifests (`fakeavceleb_paper.json` and `deepspeak_paper.json`).
3. **Visual Baseline — CUPID:** 3DMM UV texture map extraction + Masked Autoencoder (ViT) frame-level identity similarity.
4. **Spatio-Temporal Visual Detector — MOTIF:** Temporal modeling over Global + Mouth facial dynamics.
5. **Audio & Multimodal Late Fusion — WavLM-Base+:** POI-disjoint training of an Attentive Statistics Pooling classifier on frozen WavLM-Base+ features, fused with MOTIF visual scores.
6. **Cross-Dataset Benchmark Summary:** Unified comparison table across all models, setups (POI-level vs. Dataset-level), and datasets.

---

## 1. Environment Setup & Repository Cloning

Clone the unified repository (`laraatanfoglio/DeepFake-Detection`) containing `CUPID_project` and `MOTIF_project`, install `ffmpeg` and required Python libraries, and register both modules in `sys.path`.

---

## 2. Dataset Download & Preprocessing (Hugging Face)

Download and organize the datasets required for POI-based evaluation:
- **FakeAVCeleb v1.2** (evaluation queries: real and manipulated audio/video pairs).
- **VoxCeleb2** (pristine enrollment reference videos matched by speaker ID for FakeAVCeleb POIs).
- **DeepSpeak v2** (annotations + subset of fake and matched real videos).

---

## 3. Build Standardized Evaluation Manifests (`JSON`)

Construct clean JSON evaluation manifests (`fakeavceleb_paper.json` and `deepspeak_paper.json`) following the POI enrollment protocol:
- Each entry maps a `query` video and its ground-truth `label` (`0` = Real, `1` = Fake) to `10` pristine reference videos (`refs`) of the target `subject` (disjoint from the query videos).

---

## 4. Visual Baseline Inference — CUPID

Evaluate the frame-level visual POI detector (**CUPID**) on both **FakeAVCeleb** and **DeepSpeak v2**.  
For each POI, 10 reference videos (10 uniform frames each) are enrolled once, and test queries are scored via maximum cosine similarity (`fake_score = -score_S`). Metrics are reported at both **POI-level** (per-identity average) and **Dataset-level** (global threshold).

---

## 5. Spatio-Temporal Visual Inference — MOTIF

Evaluate **MOTIF**, which models temporal facial dynamics across consecutive frames (90 frames $\approx 3.6\text{s}$ at $25\text{ fps}$) through two complementary branches:
- **Global Branch:** holistic head and facial identity dynamics.
- **Mouth Branch:** fine-grained lip and articulation dynamics.
- **Fused Score:** equal-weighted combination of calibrated Global and Mouth scores.

Video decoding is accelerated via `PyAV` (`libswscale`) with local `.npz` embedding caching.

---

## 6. Audio Anti-Spoofing & Multimodal Late Fusion — WavLM-Base+

Combine spatio-temporal visual predictions from **CUPID** and **MOTIF** with an audio anti-spoofing detector built on **WavLM-Base+**:
- **Architecture:** Frozen `microsoft/wavlm-base-plus` backbone + learnable Weighted Layer Sum across all hidden states (embedding layer + 12 transformer layers) + Attentive Statistics Pooling (mean & std) + Linear classification head.
- **Evaluation Protocol:** Strict **POI-disjoint split** (`60%` subjects for training the lightweight classification head and fitting Z-score calibration parameters, `40%` unseen subjects for testing).
- **Multimodal Late Fusion:** Z-score calibration of `S_CUPID`, `S_mouth`, `S_expression`, and `S_audio`, combined via weighted sum:
  $$S_{\text{multimodal}} = w_1 S_{\text{CUPID}} + w_2 S_{\text{mouth}} + w_3 S_{\text{expression}} + w_4 S_{\text{audio}}$$

---

## Architecture

