"""
Download campus images listed in data/images/manifest.json.

For Section 2.1 (Visual Data) of the assignment. Reads the manifest, creates
one folder per category under data/images/, and downloads every entry. Skips
files that are already present so the script is safe to re-run.

Usage:
    python scripts/download_images.py
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "images" / "manifest.json"
IMAGES_DIR = ROOT / "data" / "images"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)


def main() -> int:
    if not MANIFEST.exists():
        print(f"manifest not found: {MANIFEST}", file=sys.stderr)
        return 1

    with MANIFEST.open(encoding="utf-8") as fh:
        manifest = json.load(fh)

    items = manifest.get("items", [])
    print(f"Manifest entries: {len(items)}\n")

    ok, skipped, failed = 0, 0, 0
    for entry in items:
        category = entry["category"]
        filename = entry["filename"]
        url = entry["url"]

        target_dir = IMAGES_DIR / category
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / filename

        if target.exists() and target.stat().st_size > 0:
            print(f"  SKIP  {category:>18}/{filename}  (already on disk)")
            skipped += 1
            continue

        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=20) as resp:
                target.write_bytes(resp.read())
            size_kb = target.stat().st_size / 1024
            print(f"  OK    {category:>18}/{filename}  ({size_kb:.0f} KB)")
            ok += 1
        except Exception as exc:                # noqa: BLE001
            print(f"  FAIL  {category:>18}/{filename}  -> {exc}")
            failed += 1

    print(f"\nSummary: ok={ok}  skipped={skipped}  failed={failed}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
