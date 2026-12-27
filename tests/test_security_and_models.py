"""Pure-CPU security and cross-platform ModelRegistry tests (zero-pickle law, path jail)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from photonic_apex.models import ModelRegistry, default_data_root
from photonic_apex.security import (
    ALLOWED_WEIGHT_EXTS,
    FORBIDDEN_PICKLE_EXTS,
    is_safe_filename,
    safe_resolve_under,
    sha256_file,
    validate_safe_weight_path,
)


def test_zero_pickle_weight_law_rejects_all_pickle_formats() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for bad_ext in sorted(FORBIDDEN_PICKLE_EXTS):
            p = root / f"malicious{bad_ext}"
            p.write_bytes(b"fake")
            with pytest.raises(ValueError):
                validate_safe_weight_path(p)

        for ok_ext in sorted(ALLOWED_WEIGHT_EXTS):
            p = root / f"clean{ok_ext}"
            p.write_bytes(b"clean")
            assert validate_safe_weight_path(p) == p.resolve()


def test_path_jail_blocks_directory_traversal() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        assert is_safe_filename("clean_image_01.png")
        assert not is_safe_filename("../escape.png")
        assert not is_safe_filename("sub/file.png")
        with pytest.raises(ValueError):
            safe_resolve_under(root, "../../Windows/System32/cmd.exe")

        f = root / "sample.bin"
        f.write_bytes(b"photonic-apex-test")
        h = sha256_file(f)
        assert len(h) == 64


def test_env_data_root_override_and_registry_init() -> None:
    prev = os.environ.get("PHOTONIC_APEX_HOME")
    with tempfile.TemporaryDirectory() as td:
        try:
            os.environ["PHOTONIC_APEX_HOME"] = td
            assert default_data_root() == Path(td)
            reg = ModelRegistry()
            assert reg.models_dir == Path(td) / "models" / "imagine"
            assert reg.upscalers_dir.is_dir()
            assert reg.loras_dir.is_dir()
            assert len(reg.list_packs()) >= 5
        finally:
            if prev is None:
                os.environ.pop("PHOTONIC_APEX_HOME", None)
            else:
                os.environ["PHOTONIC_APEX_HOME"] = prev
