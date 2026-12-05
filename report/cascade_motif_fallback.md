# CUPID first, MOTIF as fallback (instead of fusing z-scores)

> **Status:** proposal, simulated on the 85 test videos of the 4 identities where we ran both detectors (DeepSpeak 227, 229; FakeAVCeleb id00374, id00495). Data: `results/motif_failure/cupid/`. Details: `failure_analysis_motif.md`, Section 6.

## The idea
Instead of always running both detectors and averaging their z-scores, run them **in sequence**:

1. **CUPID** (appearance, 15 frames per video → fast) scores the video.
2. If CUPID is **very sure** it is fake (`cupid_z < −3`), flag it and stop.
3. Otherwise **MOTIF** (motion, all frames → slower, also sees lip-sync) makes the decision with its usual threshold.

In terms of decisions this is an **OR rule** (fake if CUPID is very sure *or* MOTIF says fake). The difference is in cost: MOTIF only runs on the videos CUPID does not settle.

## Why not fuse the z-scores
- **The fusion is worse than MOTIF alone.** Averaging the two z-scores lowers the AUC: DeepSpeak 0.914 → 0.904, FakeAVCeleb 0.850 → 0.800. CUPID ranks worse than MOTIF on all 4 identities, so averaging mixes a weaker score into a stronger one.
- **CUPID is blind to Wav2Lip lip-sync.** On those fakes it says "genuine", which pulls the fused score towards genuine exactly where MOTIF already struggles. In a cascade a CUPID "genuine" verdict costs nothing, because MOTIF still decides.
- **The z scales do not match.** The spread of z differs a lot between detectors, branches and datasets (std ≈ 60 on DeepSpeak vs ≈ 1.5 on FakeAVCeleb), so an equal-weight average is dominated by whichever score has the larger scale. A cascade only needs one threshold per detector.
- **A fusion always pays for both detectors.** A cascade pays for MOTIF only on the uncertain videos.

## Simulation (85 videos, same thresholds as MOTIF alone)

| Rule | Missed fakes | False alarms | MOTIF runs on |
|---|---|---|---|
| MOTIF alone | 24 / 67 | 2 / 18 | 100% |
| Cascade, `cupid_z < −3` | 24 / 67 | 2 / 18 | ~60% |
| Cascade, `cupid_z < −2` | 21 / 67 | 2 / 18 | ~53% |

At −3 we get the **same accuracy with ~40% fewer MOTIF runs**. At −2 we also catch 3 more fakes (face-swaps that MOTIF misses because of calibration) at no extra false alarms.

## Caveats
- 4 identities only, and the CUPID thresholds are chosen on the same videos: the numbers above are optimistic.
- "Very sure" is not always safe: one genuine unscripted video reaches CUPID z −24.5, so a strict threshold alone does not rule out false alarms.
- The savings vary a lot between identities, and wall-clock time has not been measured yet.
- Next step: validate the CUPID threshold on separate identities, then measure the real time saved.
