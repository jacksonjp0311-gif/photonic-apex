"""End-to-end CLI, offline refine, bench-4k, SVG card XML, SHA-256 tamper detection, and repo hygiene tests."""

from __future__ import annotations

import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from photonic_apex import cli
from photonic_apex.optics import save_rgb_f32
from photonic_apex.receipts import verify_receipt_file

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_test_scene(path: Path, h: int = 512, w: int = 768) -> Path:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([
        0.16 + 0.10 * (xx / w),
        0.20 + 0.12 * (yy / h),
        0.28 + 0.08 * (1.0 - xx / w),
    ], axis=2).astype(np.float32)
    subj = (xx >= w * 0.45) & (xx <= w * 0.85) & (yy >= h * 0.25) & (yy <= h * 0.78)
    tex = 0.26 * np.sin(xx * 0.42) * np.cos(yy * 0.38) + 0.15 * np.sin((xx + yy) * 0.8)
    for c in range(3):
        img[:, :, c] = np.where(subj, np.clip(0.52 + tex, 0.0, 1.0), img[:, :, c])
    return save_rgb_f32(img, path)


def test_cli_doctor_and_models(capsys) -> None:
    rc = cli.main(["doctor", "--brief"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "photonic-apex doctor" in out
    assert "zero_pickle_enforced: True" in out

    rc_m = cli.main(["models", "--brief"])
    assert rc_m == 0
    out_m = capsys.readouterr().out
    assert "z_image_turbo_hero" in out_m


def test_cli_refine_bench4k_svg_cards_and_receipt_tamper_detection(capsys) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = _write_test_scene(tmp / "input.png")

        # 1. Offline refine (0 MB GPU VRAM, zero ffmpeg)
        ref_img = tmp / "refined.png"
        ref_json = tmp / "refine.json"
        ref_svg = tmp / "refine.svg"
        rc = cli.main([
            "refine",
            str(src),
            "--out-img",
            str(ref_img),
            "--optics",
            "cinema_35mm",
            "--brief",
            "--out",
            str(ref_json),
            "--card-svg",
            str(ref_svg),
        ])
        assert rc == 0
        assert ref_img.is_file()
        assert "photonic-apex refine" in capsys.readouterr().out
        ET.fromstring(ref_svg.read_text(encoding="utf-8"))
        assert verify_receipt_file(ref_json)["valid"]

        # 2. bench-4k (smaller 1536x1024 canvas for fast unit test, verifies sparse tile map SVG)
        b_json = tmp / "bench.json"
        b_svg = tmp / "bench.svg"
        rc_b = cli.main([
            "bench-4k",
            str(src),
            "--width",
            "1536",
            "--height",
            "1024",
            "--tile-size",
            "512",
            "--overlap",
            "128",
            "--max-focal-tiles",
            "3",
            "--brief",
            "--out",
            str(b_json),
            "--card-svg",
            str(b_svg),
        ])
        assert rc_b == 0
        out_b = capsys.readouterr().out
        assert "photonic-apex bench-4k" in out_b
        assert "sparse_tiling:" in out_b
        ET.fromstring(b_svg.read_text(encoding="utf-8"))
        b_doc = json.loads(b_json.read_text(encoding="utf-8"))
        assert b_doc["laplacian_bandpass"]["low_freq_drift"] < b_doc["raw_hann_baseline"]["low_freq_drift"]

        # 3. verify-receipt PASS, then 1-field tamper -> FAIL (exit code 1)
        assert cli.main(["verify-receipt", str(b_json), "--brief"]) == 0
        assert "VALID" in capsys.readouterr().out

        b_doc["width"] = 9999
        b_json.write_text(json.dumps(b_doc, indent=2), encoding="utf-8")
        assert cli.main(["verify-receipt", str(b_json), "--brief"]) == 1
        assert "INVALID" in capsys.readouterr().out


def test_zero_ai_dashes_across_repository() -> None:
    em_ent = "&" + "mdash;"
    en_ent = "&" + "ndash;"
    checked = 0
    for ext in ("*.py", "*.md", "*.toml", "*.svg", "*.css", "*.js", "*.dgl"):
        for p in REPO_ROOT.rglob(ext):
            if any(part in {".git", "__pycache__", ".pytest_cache", "build", "dist"} for part in p.parts):
                continue
            txt = p.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"Em dash found in {p}"
            assert "\u2013" not in txt, f"En dash found in {p}"
            assert em_ent not in txt, f"HTML em dash entity found in {p}"
            assert en_ent not in txt, f"HTML en dash entity found in {p}"
            checked += 1
    assert checked >= 15
