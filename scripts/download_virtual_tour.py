"""
Download Berlin-specific panorama previews from the BSBI virtual tour.

Source: https://virtual-tour.berlinsbi.com/berlin
Krpano XML config: https://virtual-tour.berlinsbi.com/indexdata/index_edited.xml

The XML lists all panorama scenes (Berlin + Hamburg). Each scene folder
contains a `thumbnail.jpg` (~19 KB) and a higher-resolution `preview.jpg`
(~57 KB). We keep `preview.jpg` for use as visual data in Section 2.1.

Filters: scenes whose folder name contains "hamburg" (case-insensitive) are
skipped — they belong to the Hamburg campus tour, not Berlin.

Output:
    data/images/_raw_vt/<folder_name>/preview.jpg
    .tmp_vt_downloads.json  (manifest of what was downloaded)

The images are downloaded into a staging folder so they can be visually
inspected and then moved into the correct KB-category folder.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
XML_PATH = ROOT / ".tmp_vt_config.xml"
OUT_DIR = ROOT / "data" / "images" / "_raw_vt"
MANIFEST_OUT = ROOT / ".tmp_vt_downloads.json"

BASE_URL = "https://virtual-tour.berlinsbi.com/indexdata"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def parse_scenes(xml_text: str) -> list[dict]:
    """Return list of {scene_id, folder, title?} for every pano_cms_* scene."""
    out: list[dict] = []
    # Each scene's opening tag spans multiple lines and contains the thumburl.
    # Match name + everything up to and including the thumburl line.
    open_tag_pat = re.compile(
        r'<scene name="(pano_cms_[^"]+)"'
        r'[^>]*?thumburl="%FIRSTXML%/([^"/]+)/thumbnail\.jpg',
        re.DOTALL,
    )
    # Title arrives later as a <data name="en_<scene>_title">CDATA</data> block.
    title_pat = re.compile(
        r'<data name="en_(pano_cms_[^"_]+)_title"><!\[CDATA\[([^\]]+)\]\]'
    )
    titles = {m.group(1): m.group(2) for m in title_pat.finditer(xml_text)}

    for m in open_tag_pat.finditer(xml_text):
        scene_id = m.group(1)
        folder = m.group(2)
        out.append({
            "scene_id": scene_id,
            "folder": folder,
            "title": titles.get(scene_id, ""),
        })
    return out


def is_hamburg(folder: str) -> bool:
    return "hamburg" in folder.lower()


def fetch(url: str, dest: Path) -> int | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            ct = resp.headers.get("Content-Type", "")
            if "image" not in ct:
                return None
            data = resp.read()
    except Exception as exc:                # noqa: BLE001
        print(f"  FAIL  {url} -> {exc}")
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return len(data)


def main() -> int:
    if not XML_PATH.exists():
        print(f"missing: {XML_PATH}", file=sys.stderr)
        return 1
    xml_text = XML_PATH.read_text(encoding="utf-8", errors="replace")
    scenes = parse_scenes(xml_text)
    print(f"Total pano_cms scenes parsed: {len(scenes)}")

    # Dedupe by folder (some scenes share the same folder; keep first)
    seen: set[str] = set()
    unique: list[dict] = []
    for s in scenes:
        if s["folder"] in seen:
            continue
        seen.add(s["folder"])
        unique.append(s)
    print(f"Unique scene folders : {len(unique)}")

    berlin = [s for s in unique if not is_hamburg(s["folder"])]
    hamburg = [s for s in unique if is_hamburg(s["folder"])]
    print(f"Berlin-only          : {len(berlin)}")
    print(f"Hamburg (skipped)    : {len(hamburg)}\n")

    # Use thumbnail.jpg (single equirectangular frame) — preview.jpg returns a
    # 6-cube-face stack which is unusable as a normal single-view photo.
    downloaded: list[dict] = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for s in berlin:
        url = f"{BASE_URL}/{s['folder']}/thumbnail.jpg"
        dest = OUT_DIR / f"{s['folder']}.jpg"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  SKIP  {s['folder']}  (already on disk)")
            downloaded.append({**s, "url": url, "file": str(dest.relative_to(ROOT))})
            continue
        size = fetch(url, dest)
        if size:
            print(f"  OK    {s['folder']:55s} ({size // 1024} KB)")
            downloaded.append({**s, "url": url, "file": str(dest.relative_to(ROOT))})

    MANIFEST_OUT.write_text(json.dumps(downloaded, indent=2), encoding="utf-8")
    print(f"\nDownloaded {len(downloaded)} previews into {OUT_DIR.relative_to(ROOT)}")
    print(f"Staging manifest: {MANIFEST_OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
