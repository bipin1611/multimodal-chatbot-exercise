"""
Move classified virtual-tour panoramas from data/images/_raw_vt/ into the
correct KB-category folder under data/images/<category>/, and append new
entries to data/images/manifest.json with proper provenance.

Classifications were derived by visual inspection of each scene's
thumbnail.jpg (equirectangular 360° projection) downloaded from
https://virtual-tour.berlinsbi.com/.

Source folder format: CMS_<descriptive-or-numeric>_<scene_hash>.jpg
Target folder format: data/images/<category>/vt_<short_name>.jpg
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "images" / "_raw_vt"
IMG_DIR = ROOT / "data" / "images"
MANIFEST = IMG_DIR / "manifest.json"

BASE_VT_URL = "https://virtual-tour.berlinsbi.com/indexdata"

# (source_filename_stem, category, target_basename, description)
CLASSIFICATIONS: list[tuple[str, str, str, str]] = [
    # Descriptive-name scenes
    ("CMS_main-entrance-bsbi-berlin_6hlg6shcq", "main_building",
     "vt_main_entrance_360.jpg",
     "360° equirectangular view of the Alte Post main entrance from the street."),
    ("CMS_bsbi-01_0cfsrispt", "lecture_hall",
     "vt_seminar_room_u_shape.jpg",
     "Seminar room with U-shaped tables, projector and whiteboard."),
    ("CMS_bsbi-classroom-1_0vpkj1lvz", "lecture_hall",
     "vt_classroom_1_active.jpg",
     "Active classroom with seated students, projection screen and instructor."),
    ("CMS_bsbi-classroom-2_qfvhqkpip", "lecture_hall",
     "vt_classroom_2_active.jpg",
     "Active classroom with seated students and projection screen."),
    ("CMS_bsbi-classroom-3_htevhjjum", "lecture_hall",
     "vt_classroom_3_active.jpg",
     "Active classroom with seated students and projection screen."),
    ("CMS_bsbi-photo-studio-1_uxlvvw1tg", "studio",
     "vt_photo_studio_1.jpg",
     "Photo studio with softboxes, lighting rig and people."),
    ("CMS_bsbi-photo-studio-2_zybuqgqem", "studio",
     "vt_photo_studio_2.jpg",
     "Photo studio with backdrop, red prop chair and lighting equipment."),

    # CMS_01–09
    ("CMS_01_rnv6u5tbg", "main_building",
     "vt_atrium_timber_beams.jpg",
     "Top-floor atrium / circulation area with exposed timber roof beams."),
    ("CMS_02_hzacmuwfe", "lecture_hall",
     "vt_lecture_screen_session.jpg",
     "Classroom with seated students facing a projector and lecturer."),
    ("CMS_03_a5cxgkpix", "prayer_room",
     "vt_prayer_reflection_room.jpg",
     "Quiet reflection / prayer room with prayer mat and minimal furnishing."),
    ("CMS_04_fxp1c9xxx", "student_service",
     "vt_first_aid_room.jpg",
     "First-aid / wellness room with a treatment couch."),
    ("CMS_6_0m6iuykq6", "faculty_office",
     "vt_open_office_1.jpg",
     "Open-plan office with workstations and large windows."),
    ("CMS_07_tum2reqpy", "faculty_office",
     "vt_office_workstation.jpg",
     "Office space with desks, chairs and computer equipment."),
    ("CMS_08_bi97andb4", "faculty_office",
     "vt_open_office_2.jpg",
     "Open-plan office with multiple staff workstations."),
    ("CMS_09_hlihoezpa", "lab",
     "vt_it_lab_workstations.jpg",
     "IT laboratory with rows of student workstations."),

    # CMS_10–19
    ("CMS_10_l16xg5lr8", "lecture_hall",
     "vt_classroom_rows.jpg",
     "Classroom with rows of student tables and presentation display."),
    ("CMS_11_q2tyietkj", "faculty_office",
     "vt_attic_open_office_1.jpg",
     "Top-floor open-plan office under exposed timber A-frame beams."),
    ("CMS_12_xupqzd8ff", "faculty_office",
     "vt_attic_open_office_2.jpg",
     "Top-floor open-plan office with timber beams and shared desks."),
    ("CMS_13_kc2p6yn3i", "student_service",
     "vt_info_counter.jpg",
     "Information counter / student service desk with mural wall."),
    ("CMS_14_i8cazsprf", "lecture_hall",
     "vt_seminar_screen.jpg",
     "Seminar room with students and presenter at front screen."),
    ("CMS_15_l5r4kkrhf", "faculty_office",
     "vt_office_open_2.jpg",
     "Office with paired workstations and large windows."),
    ("CMS_16_kqesr6am0", "lecture_hall",
     "vt_seminar_tables.jpg",
     "Seminar room with multiple tables and projector screen."),
    ("CMS_17_qlx0fcgcd", "recreational",
     "vt_rooftop_terrace_1.jpg",
     "Rooftop terrace with red railings and wooden decking."),
    ("CMS_18_lnkljuey0", "lecture_hall",
     "vt_seminar_audience.jpg",
     "Seminar room with audience and presenter."),
    ("CMS_19_xbxpvv3fo", "faculty_office",
     "vt_small_office.jpg",
     "Small office with two workstations."),

    # CMS_20–32 + 29-copy + 05
    ("CMS_20_vammtahhk", "main_building",
     "vt_corridor_infoboards.jpg",
     "Internal corridor with staircase and circular info-board wall display."),
    ("CMS_21_iffjvkwuj", "reception",
     "vt_welcome_reception.jpg",
     "Reception area with 'WELCOME' wall mural and visitor seating."),
    ("CMS_22_cabk45hbs", "cafeteria",
     "vt_cafe_vending_tables.jpg",
     "Cafeteria with communal tables, vending machines and graphic wall art."),
    ("CMS_23_jwwggpiwo", "cafeteria",
     "vt_cafe_arched_windows.jpg",
     "Café / lounge with long communal tables and tall arched windows."),
    ("CMS_24_q4zpihdfw", "lecture_hall",
     "vt_classroom_curved_desks.jpg",
     "Classroom with curved table layout and presentation screen."),
    ("CMS_25_nctf8hskr", "recreational",
     "vt_courtyard_red_brick.jpg",
     "Inner courtyard with red brick walls and wooden decking."),
    ("CMS_26_ncgjevoct", "lounge",
     "vt_history_wall_lounge.jpg",
     "Lounge with 'History of Alte Post' interpretive wall display."),
    ("CMS_27_dqd3lepfe", "student_service",
     "vt_admin_corridor.jpg",
     "Administrative corridor with info displays and meeting area."),
    ("CMS_28_mnqhp9zbr", "lecture_hall",
     "vt_classroom_active_2.jpg",
     "Active classroom with seated students, lecturer and screen."),
    ("CMS_29_stsud8zrn", "faculty_office",
     "vt_boardroom_1.jpg",
     "Boardroom with oval blue table, flags and skylight."),
    ("CMS_29-copy_7br7k4lwh", "lounge",
     "vt_attic_blue_lounge.jpg",
     "Top-floor lounge / breakout space with timber beams and blue benches."),
    ("CMS_30_t40gpaftf", "faculty_office",
     "vt_boardroom_2.jpg",
     "Boardroom with oval blue table and skylight (alternative angle)."),
    ("CMS_31_qimbxt7hd", "recreational",
     "vt_rooftop_terrace_2.jpg",
     "Rooftop terrace under blue sky, wooden decking and red railings."),
    ("CMS_32_4o5rf8flu", "main_building",
     "vt_entrance_hall_brick.jpg",
     "Entrance hall with brick walls and glass interior doors."),
    ("CMS_05_m2fvkrh31", "studio",
     "vt_green_screen_studio.jpg",
     "Video studio with green screen, professional lighting and tripods."),
]


def main() -> int:
    if not RAW_DIR.exists():
        print(f"missing: {RAW_DIR}")
        return 1

    # Load existing manifest
    with MANIFEST.open(encoding="utf-8") as fh:
        manifest = json.load(fh)

    new_entries: list[dict] = []
    moved, missing = 0, 0
    for src_stem, category, target_name, description in CLASSIFICATIONS:
        src = RAW_DIR / f"{src_stem}.jpg"
        if not src.exists():
            print(f"  MISS  {src_stem}")
            missing += 1
            continue
        target_dir = IMG_DIR / category
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / target_name
        shutil.move(str(src), str(target))
        new_entries.append({
            "category": category,
            "filename": target_name,
            "url": f"{BASE_VT_URL}/{src_stem}/thumbnail.jpg",
            "source_page": "https://virtual-tour.berlinsbi.com/berlin",
            "description": description,
            "format": "360_equirectangular",
        })
        moved += 1
        print(f"  MV    {category:>18}/{target_name}")

    # Update manifest
    existing_categories = set(manifest.get("category_index", []))
    new_categories = {c for _, c, _, _ in CLASSIFICATIONS} - existing_categories
    manifest["category_index"] = sorted(existing_categories | new_categories)
    manifest["items"].extend(new_entries)

    # Update license_note to reflect the second source
    manifest["license_note"] = (
        "Images sourced from berlinsbi.com and "
        "virtual-tour.berlinsbi.com are reproduced here under fair-dealing "
        "for non-commercial academic study (UK CDPA 1988 s.29 / German UrhG "
        "§60a). They are used solely to demonstrate the multimodal retrieval "
        "pipeline for this assignment and will not be redistributed. The "
        "virtual-tour images are 360° equirectangular thumbnails (single "
        "frame per panorama scene). This will be acknowledged in the "
        "Section 7 (Ethics & Regulatory) report."
    )

    with MANIFEST.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    # Clean up staging folder if empty
    leftover = list(RAW_DIR.iterdir())
    if not leftover:
        RAW_DIR.rmdir()
        print(f"\nRemoved empty staging folder: {RAW_DIR.relative_to(ROOT)}")
    else:
        print(f"\n{len(leftover)} files remain in staging folder:")
        for f in leftover:
            print(f"  {f.name}")

    print(f"\nSummary: moved={moved}  missing={missing}")
    return 0 if missing == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
