# MOTIF failure analysis

**Setup.** 520 test videos: DeepSpeak (12 identities, 96 genuine, 245 fake) and FakeAVCeleb (15 identities, 15 genuine, 149 fake). 10 genuine references per identity, MOTIF's per-identity z-score, errors counted at the dataset-level EER threshold. Fused AUC: **0.98 on DeepSpeak, 0.80 on FakeAVCeleb**.

## Where MOTIF fails

| Error | How often | What it looks like |
|---|---|---|
| **Missed fakes: FakeAVCeleb lip-sync (Wav2Lip)** | 50–60% missed (AUC 0.62–0.69); 33 of the 39 missed FakeAVCeleb fakes | frontal, low-resolution clips where only the mouth is regenerated |
| **False alarms: spontaneous speech** | 25% of DeepSpeak unscripted genuine videos, 0% of read sentences | the person talks freely, moves and gestures more |
| **False alarms after a video call** | 88–100% of DeepSpeak genuine videos after Meet/Teams/Zoom (AUC 0.99 → 0.72–0.85) | the same genuine clip, received through the call |

Everything else works well: face-swaps (AUC 0.999 on DeepSpeak), DeepSpeak avatars and lip-syncs (AUC ≥ 0.96).

## Why

1. **Wav2Lip leaves the motion untouched.** MOTIF models how a face moves. Wav2Lip only repaints a small, blurry mouth, so head pose and facial dynamics are still those of the real person. The mouth branch catches some of them (33% of lip-syncs are caught *only* by it), but at this resolution there is little motion to see.
2. **The references cover only one speaking style.** 89% of the DeepSpeak references are short read sentences, so spontaneous speech looks "not like this person". **Tested:** re-enrolling with some unscripted references (same number of references) cuts these false alarms from 6/24 to 2/24 and raises the AUC from 0.981 to 0.992. It is a reference problem, not a method problem.
3. **The references are too similar to each other.** DeepSpeak references come from one clean session, so the leave-one-out spread is tiny (σ ≈ 0.002 vs 0.05 with VoxCeleb2 on FakeAVCeleb). Any small change in the video produces huge z-scores. This is why a video call, which only adds compression and rescaling, flags almost every genuine video, and why FakeAVCeleb (already compressed, varied YouTube references) is barely affected. It also makes thresholds non-transferable between datasets (EER threshold −1.6 vs −0.2).

**Ruled out:** max-over-windows aggregation (it gives the best AUC), frame rate, clip length, face-detection failures. Head pose has only a weak effect (turned heads lower the score of FakeAVCeleb genuine videos).

## Does CUPID help? (4 hardest identities, 85 videos)

**Where it helps: face-swaps that MOTIF misses because of calibration.** CUPID looks at appearance (face texture), so it clearly separates face-swaps. On FakeAVCeleb id00495, MOTIF misses 4 face-swaps at the threshold; CUPID places them clearly below the genuine video. In a cascade (CUPID first with a strict threshold, MOTIF otherwise) this catches 3 more fakes with no extra false alarms, and MOTIF runs on only ~53–60% of the videos (see `cascade_motif_fallback.md`).

**Where it does not help, and why:**
- **Wav2Lip:** CUPID is even blinder than MOTIF: all 8 Wav2Lip videos look *more* genuine to it than the genuine video. The regenerated mouth is too small and blurry to change the face texture, so both cues miss it.
- **Bad references (identity 229) and spontaneous speech:** CUPID fails on the same videos as MOTIF (Spearman ρ 0.57–0.89 between their scores). 229's references are inconsistent for both, and the unscripted genuine videos MOTIF flags are also the most suspicious for CUPID. These are reference problems, so changing the cue does not fix them.
- **Overall:** MOTIF ranks at least as well as CUPID on all 4 identities, and averaging their z-scores makes things worse (AUC 0.914 → 0.904 DeepSpeak, 0.850 → 0.800 FakeAVCeleb).

## Takeaways
- MOTIF's real weaknesses are **low-resolution lip-sync** and **narrow references** (single style, single session). The second one also explains the collapse after video calls.
- **Better references** (spontaneous speech, several sessions, recorded through the call) fix most false alarms; CUPID does not. **Tested for calls:** with references passed through Meet, MOTIF's AUC on Meet-received clips goes back from 0.83 to 0.96, and its DeepSpeak false alarms drop from 15/16 to 1/16 (see `architecture_rtc.md`).
- **Lip-sync needs a different cue:** neither motion nor face texture sees it; a local mouth-artefact detector would.

**Limitations.** Small sample (27 identities, 1 genuine test video per FakeAVCeleb identity, CUPID on 4 identities), thresholds set on the test data, single-session DeepSpeak references (optimistic results).

**Data and figures:** `results/motif_failure/` (`report_fig1_global_vs_mouth.png`, `report_fig2_errors.png`), `rtc/report_fig3_rtc.png`, `cupid/`, `reenroll/reenroll_fig.png`.
