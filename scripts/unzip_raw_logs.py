"""Restore the per-decision raw logs from results/raw_logs_*.zip.

    python scripts/unzip_raw_logs.py            # all archives (about 70 MB zipped)
    python scripts/unzip_raw_logs.py 32b v2     # only raw_logs_32b.zip and raw_logs_v2.zip

Each archive restores results/<experiment>/raw/*.jsonl (one file per game: table, menu, prompts,
answer, outcome for every decision). The analysis scripts in experiments/ and the demo's
"Also list games unzipped" option read these files. Files that already exist are left unchanged.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# Archives whose paths start below results/<experiment>/ instead of at the repository root.
TARGET = {"lora_datagen": RESULTS / "lora_datagen"}


def unzip(archive: Path) -> tuple[int, int]:
    """Extract one archive; return (files written, files already present)."""
    name = archive.stem.removeprefix("raw_logs_")
    dest = TARGET.get(name, ROOT).resolve()
    written = kept = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            out = (dest / info.filename).resolve()
            if not out.is_relative_to(dest):  # never write outside the target folder
                raise ValueError(f"{archive.name}: unsafe path {info.filename!r}")
            if info.is_dir():
                out.mkdir(parents=True, exist_ok=True)
            elif out.exists():
                kept += 1
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(info))
                written += 1
    return written, kept


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="archive names without 'raw_logs_' (default: all)")
    a = ap.parse_args(argv)
    archives = sorted(RESULTS.glob("raw_logs_*.zip"))
    if a.names:
        wanted = {f"raw_logs_{n}.zip" for n in a.names}
        missing = wanted - {p.name for p in archives}
        if missing:
            ap.error(f"not found: {sorted(missing)}; available: {[p.stem[9:] for p in archives]}")
        archives = [p for p in archives if p.name in wanted]
    if not archives:
        print("No results/raw_logs_*.zip found. Run from a full clone of the repository.", file=sys.stderr)
        return 1
    for archive in archives:
        written, kept = unzip(archive)
        print(f"{archive.name}: {written} files written, {kept} already present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
