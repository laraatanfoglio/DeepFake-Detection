# RTC dataset: procedure

Script: [`rtc_tool.py`](rtc_tool.py). Requirements: Python 3.10+, `numpy`, `ffmpeg` and `ffprobe` on the PATH (Windows: `winget install Gyan.FFmpeg`).
On PCs with little RAM add `--threads 2` right after `rtc_tool.py`. Alternatively, `select` and `build` also run on Kaggle.

## First of all: automatic test (about 1–2 minutes)

```bash
python test_rtc_tool.py ../../rtc_selftest
```

It creates synthetic videos and a simulated call, then runs `select`, `build` and `split`. It must print `TEST PASSED`. If it fails, share the full output before using the real data.

## What to share after `build`

- **`playlist.mp4` and `timeline.csv`** → to whoever sends and whoever receives in the call.
- **`clean/`** → stays with whoever has the datasets: it must be re-scored with the 4 branches.
- **The receiver's recordings (`.mkv`) and the webrtc-internals dump** → go back to whoever has `timeline.csv` and runs `split`.

## 0. Manifest (one for all datasets)

CSV, one row per video:

| column | values |
|---|---|
| `dataset` | `FakeAVCeleb`, `DeepSpeak` |
| `poi` | identity ID |
| `video_id` | video ID |
| `path` | file path |
| `role` | `reference` or `test` |
| `attack` | `real` for genuine videos; for fakes the attack type, e.g. `faceswap`, `lipsync`, `fvfa`, `rvfa` |
| `label_video`, `label_audio` | `real` / `fake` |
| `valid` (optional) | `1` if the clip has a valid clean score in all 4 branches |

## 1. Selection (fixed seed, identities drawn at random)

```bash
python rtc_tool.py select --manifest manifest.csv --dataset FakeAVCeleb \
    --n-poi 8 --n-real 2 --n-per-attack 1 --attacks faceswap lipsync fvfa rvfa \
    --seed 0 --out work_fav/selection.csv
```

## 2. Playlist

```bash
python rtc_tool.py build --selection work_fav/selection.csv --manifest manifest.csv \
    --out work_fav --width 1280 --height 720
```

The command produces:
- **`work_fav/clean/cXX.mp4`**: the clean reference versions. They must be re-scored with the 4 branches, because clips longer than 15 s are trimmed.
- **`work_fav/playlist.mp4`**: 25 s of warm-up, then [green separator + tone, clip] × N, then a final separator.
- **`work_fav/timeline.csv`**: start and end of each clip. Needed in step 4.

## 3. Call session

**Sender**
- OBS: *Media Source* = `playlist.mp4`, **Loop off**.
- Canvas and output at the same resolution and fps as the playlist.
- Start the *Virtual Camera*.
- Audio monitoring on *CABLE Input*.
- In Meet or Zoom: camera *OBS Virtual Camera*, microphone *CABLE Output*. Disable effects and noise suppression.

**Receiver**
- Before joining the call: open `chrome://webrtc-internals`.
- Pin the sender full screen.
- OBS: *Window Capture* + desktop audio, high-quality **MKV** recording (CRF ≤ 18), constant fps.
- Start recording **before** the playlist starts and stop it **after** the last separator.
- At the end of the call, *Create Dump* in webrtc-internals.

**Write down for each session:** platform, date and time, video and audio settings, network used.

## 4. Splitting the recording

```bash
python rtc_tool.py split --recording rec_meet_fav.mkv --timeline work_fav/timeline.csv \
    --out work_fav/received/meet
```

- **Output:** `received/meet/cXX.mp4`, i.e. the video tile cropped automatically from the green of the separators, and `split_report.csv`, with expected and received durations.
- **Clips marked `CHECK`:** duration off by more than ±0.3 s. Inspect them manually: dropped frames, or a long freeze.
- **Wrong crop:** if the tile is not cropped correctly, pass `--crop w:h:x:y` by hand.
- **Pairs:** `clean/cXX.mp4` ↔ `received/<platform>/cXX.mp4`.

## 5. WebRTC statistics

```bash
python webrtc_stats.py --dump webrtc_internals_dump.txt --times orari.txt \
    --session rec_meet_fav.mkv=work_fav/received/meet \
    --session rec_zoom_fav.mkv=work_fav/received/zoom --out webrtc
```

The times file has one line per recording: `name.mkv | start dd/mm/yyyy hh:mm:ss | end dd/mm/yyyy hh:mm:ss`. The platform is read from the recording name (`meet`, `zoom`, `teams`).

Parses the webrtc-internals dump (main inbound video stream, one sample per second) and aligns it with the recordings (start times in `orari.txt`) and with the clips of `split_report.csv`. Outputs `timeseries_<platform>.csv`, `per_session.csv` and `per_clip.csv` (resolution, fps, bitrate, freezes, packet loss, jitter, codec per clip). Run `python webrtc_stats.py -h` for the exact options.

Before scoring with the 4 branches: resample the videos to 25 fps (MOTIF uses 75-frame windows) and the audio to 16 kHz (WavLM).
