# DeepFake Detection in VideoConference

**Course:** Trends and Applications of Computer Vision, University of Trento (A.Y. 2026/27)
**Team:** Marco Massa, Gianluca Rota, Lara Tanfoglio
**Area:** T1, Multimedia Forensics
**Starting point:** Affatato et al., *CUPID: Reconstructing UV Texture Maps for Interpretable Person-of-Interest Deepfake Detection*, arXiv 2026

---

## 1. Goal

CUPID detects manipulations of the **visual identity** of a Person-of-Interest (POI) by comparing the appearance of the face with a few genuine reference videos of the same person. This project extends it towards **videoconferencing**:

1. **Temporal cues:** add **MOTIF**, which models face and lip motion over time.
2. **Audio:** add two **WavLM-Base+** branches, speaker verification (is this the POI's voice?) and anti-spoofing (is this voice synthetic?).
3. **Evaluation on two audio-visual datasets:** FakeAVCeleb (references from VoxCeleb2) and DeepSpeak v2.
4. **Real calls:** evaluate the architecture on clips transmitted through Google Meet, Microsoft Teams and Zoom, and on offline H.264 compression.

CUPID and MOTIF are the official `polimi-ispl` implementations, used for inference only with frozen encoders.

---

## 2. Final architecture: a cascade

The initial proposal was a weighted late fusion of z-scores. On a first test it was worse than MOTIF alone (lower AUC, incompatible z scales), so it was replaced by a **cascade with an OR rule**: the branches run from the cheapest to the most expensive, and a clip is fake as soon as one branch flags it.

```mermaid
flowchart TD
    Q["Clip to evaluate"] --> SV["WavLM-Base+ SV<br/>speaker verification, z < -3"]
    SV -- alert --> F1["FAKE"]
    SV -- no alert --> AS["WavLM-Base+ with LoRA<br/>anti-spoofing, P >= 0.539"]
    AS -- alert --> F2["FAKE"]
    AS -- no alert --> CU["CUPID<br/>facial appearance, z < -3"]
    CU -- alert --> F3["FAKE"]
    CU -- no alert --> MO["MOTIF<br/>face and lip motion, z <= -1.59 DS / -0.22 FAV"]
    MO -- alert --> F4["FAKE"]
    MO -- no alert --> R["GENUINE"]
```

- **Per-person calibration:** SV, CUPID and MOTIF scores are standardised against the POI's own references (leave-one-out over the 10 references), so `z` measures how far a query is from the typical similarity among that person's genuine videos.
- **Thresholds:** SV and CUPID at z < −3 (deliberately strict, to limit false alarms in an OR rule); anti-spoofing at its EER on external validation data; MOTIF at its EER on the pilot subset. No threshold was optimised: calibrating them on separate data is the main open point.
- **Cost:** about 0.03 s per clip for each audio branch, 0.7 s for CUPID and 5 s for MOTIF (T4 GPU). The decision does not depend on the order; the order only reduces the cost.

---

## 3. Main results

| Evaluation | Data | Result |
|---|---|---|
| Pilot subset | 520 queries, 27 POIs | BA **90.5%** (CUPID alone: 72.4%) |
| Full manifest | 2,499 queries, 104 POIs | BA **86.8%**, 33 / 1,607 fakes missed |
| Full manifest, held out | 1,979 queries not used for any threshold | BA **86.4%** |
| Real calls, original references | 104 clips × Meet / Teams / Zoom | BA 53–57% (genuine clips flagged) |
| Real calls, references sent through Meet | Meet / Teams | BA **81.5% / 80.0%** |
| Offline H.264 on the pilot | CRF 23 / CRF 40 | BA 80.1% / 56.9% |

The cascade misses very few fakes; its weak point is false alarms, which depend on the references (spread, session, spontaneous speech) and on the untuned thresholds. After a call the visual branches flag genuine clips because of the quality mismatch with clean references; references recorded through a call recover most of the accuracy.

---

## 4. Repository structure

```text
DeepFake-Detection/
├── kaggle/                        # Kaggle notebooks (T4)
│   ├── full_architecture.ipynb    #   final cascade (pilot, full manifest, RTC, compression)
│   ├── motif_failure_analysis.ipynb, cupid_full_run.ipynb, cupid_check_poi.ipynb
│   ├── speaker_verification.ipynb, wavlm_train_external.ipynb, wavlm_eval_subset.ipynb
│   └── demo_cupid_motif_kaggle.ipynb   # first CUPID + MOTIF demo
├── colab/                         # Colab versions (same code as kaggle/, Drive resume)
│   ├── full_architecture_colab.ipynb
│   ├── compress_subset_local.py   #   offline H.264 encoding of the pilot subset
│   └── download_datasets_colab.ipynb, motif_failure_analysis_colab.ipynb, wavlm_eval_subset_colab.ipynb
├── shared_subset/                 # the 520-query pilot subset shared by all branches
├── rtc/                           # tools to record and cut the real-call corpus (Meet, Teams, Zoom)
├── results/
│   ├── architecture/              # one folder per cascade run (results.csv, summary.csv, timings, ...)
│   └── motif_failure/             # single-branch results: MOTIF, CUPID, SV, anti-spoofing
├── report/                        # analysis reports (Markdown) for every experiment
├── deepfake_detection_in_videoconference*.ipynb   # initial end-to-end prototype (weighted fusion)
└── README.md
```

### Reports

| Report | Content |
|---|---|
| [`failure_analysis_motif.md`](report/failure_analysis_motif.md) | where and why MOTIF fails on the pilot subset |
| [`cascade_motif_fallback.md`](report/cascade_motif_fallback.md) | why the z-score fusion was dropped for a cascade |
| [`wavlm_sv_analysis.md`](report/wavlm_sv_analysis.md) | anti-spoofing trained on external data, speaker verification |
| [`full_architecture_subset.md`](report/full_architecture_subset.md) | the four-branch cascade on the pilot subset |
| [`full_architecture_manifest.md`](report/full_architecture_manifest.md) | the cascade on the full manifest (2,499 queries) |
| [`full_architecture_subset_compression.md`](report/full_architecture_subset_compression.md) | the pilot under offline H.264 compression |
| [`architecture_rtc.md`](report/architecture_rtc.md) | real calls on Meet, Teams and Zoom, references through Meet |

---

## 5. Reproducing the results

1. **Data:** DeepSpeak v2 and FakeAVCeleb (with VoxCeleb2 references) from Hugging Face, with `colab/download_datasets_colab.ipynb` or `shared_subset/download_motif_subset.ipynb` for the pilot subset.
2. **Anti-spoofing weights:** `kaggle/wavlm_train_external.ipynb` trains the LoRA detector once on ASVspoof 5 + In-the-Wild and fixes its threshold on validation data.
3. **Cascade:** `kaggle/full_architecture.ipynb` (or `colab/full_architecture_colab.ipynb`). The first cell selects the manifest (pilot, full manifest, RTC) and the stages; the notebook writes the files found in `results/architecture/`.
4. **Real calls:** `rtc/README.md` describes how the call corpus was recorded and cut.

---

## 6. References

- G. Affatato et al., *CUPID: Reconstructing UV Texture Maps for Interpretable Person-of-Interest Deepfake Detection*, arXiv 2026.
- G. Affatato, S. Mandelli, P. Bestagini, S. Tubaro, *MOTIF: Person-of-Interest Deepfake Detection Beyond 3DMM Coefficients*, arXiv 2026.
- S. Chen et al., *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*, IEEE JSTSP 2022.
- E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- H. Khalid et al., *FakeAVCeleb: A Novel Audio-Video Multimodal Deepfake Dataset*, NeurIPS Datasets and Benchmarks 2021.
- S. Barrington, M. Boháček, H. Farid, *The DeepSpeak Dataset*, arXiv 2024.
- J. Xue et al., *RTCFake: Speech Deepfake Detection in Real-Time Communication*, Findings of ACL 2026.
