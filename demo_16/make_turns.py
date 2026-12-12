#!/usr/bin/env python3
"""Write the turn sheets of the two demo calls: turns_call1.csv (references) and
turns_call2.csv (tests). One row per turn, in speaking order. If the real order of a
call differs (a turn skipped, swapped or repeated), edit the CSV to match it before 'cut'."""
import csv
from pathlib import Path

NAMES = ["marco", "lara", "gianluca"]                       # speaking order inside each round
ATTACKER = {"marco": "lara", "lara": "gianluca", "gianluca": "marco"}   # POI -> who transmits its fakes
VICTIM = {v: k for k, v in ATTACKER.items()}                # transmitter -> impersonated POI
FIELDS = ["tile", "poi", "role", "attack", "label_video", "label_audio", "note"]

REF_ROUNDS = ["R1", "R2", "R3", "R4", "R5",
              "libero: cosa hai fatto ieri", "libero: piatto preferito", "libero: un viaggio",
              "libero: vacanze di Natale", "libero: la stanza"]
TEST_REAL = ["T1", "T3", "libero: film o serie recente", "libero: cosa pensi del corso"]
# attack -> (label_video, label_audio)
FAKES = {"faceswap": ("fake", "real"),          # attacker's video and voice, POI's face
         "faceswap_clone": ("fake", "fake"),    # attacker's video, POI's face, POI's cloned voice
         "lipsync": ("fake", "fake"),           # POI's video, lips redone on the cloned voice
         "voice_clone": ("real", "fake")}       # POI's real video, cloned voice


def main():
    here = Path(__file__).resolve().parent
    rows = [{"tile": n, "poi": n, "role": "reference", "attack": "real", "label_video": "real",
             "label_audio": "real", "note": r} for r in REF_ROUNDS for n in NAMES]
    with open(here / "turns_call1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    rows = [{"tile": n, "poi": n, "role": "test", "attack": "real", "label_video": "real",
             "label_audio": "real", "note": r} for r in TEST_REAL for n in NAMES]
    for attack, (lv, la) in FAKES.items():
        for n in NAMES:
            v = VICTIM[n]
            rows.append({"tile": n, "poi": v, "role": "test", "attack": attack, "label_video": lv,
                         "label_audio": la, "note": f"play fake_{v}_{attack}.mp4"})
    with open(here / "turns_call2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("written turns_call1.csv (30 turns) and turns_call2.csv (24 turns)")


if __name__ == "__main__":
    main()
