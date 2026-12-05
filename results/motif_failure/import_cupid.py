"""Import a CUPID results zip downloaded from Kaggle (cupid_check.zip).

Usage (inside results/motif_failure):
    python import_cupid.py                 # takes the most recent cupid_check*.zip in Downloads
    python import_cupid.py path.zip        # or a specific zip

What it does:
  1. extracts the CSVs into cupid/ (they accumulate across Kaggle sessions);
  2. copies the figure into the identity folder: videos/<dataset>_<identity>/cupid_vs_motif.png;
  3. regenerates the sheets (videos/<dataset>_<identity>/sheet.md) with the CUPID columns.
     CUPID's EER threshold is recomputed here over ALL imported identities, per dataset.
"""
import sys
import zipfile
from pathlib import Path

import make_poi_sheets

HERE = Path(__file__).parent


def main():
    if len(sys.argv) > 1:
        zp = Path(sys.argv[1])
    else:
        zips = sorted((Path.home() / "Downloads").glob("cupid_check*.zip"), key=lambda p: p.stat().st_mtime)
        if not zips:
            sys.exit("no cupid_check*.zip in Downloads: pass the path of the zip")
        zp = zips[-1]
    print("zip:", zp)
    dst = HERE / "cupid"
    dst.mkdir(exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        for name in z.namelist():
            if name.endswith((".csv", ".png")) and "/" not in name.strip("/"):
                (dst / name).write_bytes(z.read(name))
                print("  ", name)
                if name.startswith("cupid_vs_motif_") and name.endswith(".png"):
                    key = name[len("cupid_vs_motif_"):-4]
                    folder = HERE / "videos" / key
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "cupid_vs_motif.png").write_bytes(z.read(name))
    make_poi_sheets.main()
    print("identities with CUPID:", sorted(p.stem[len("cupid_"):] for p in dst.glob("cupid_*.csv")))


if __name__ == "__main__":
    main()
