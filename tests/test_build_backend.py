"""The build backend (build_backend.py): the README's relative links
absolute at the release tag (PyPI's project page), the version pinned."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # (build_backend.py)

import build_backend  # noqa: E402


def test_build_wheel_pins_version_before_rewriting_readme(monkeypatch, tmp_path: Path) -> None:
    readme_path = tmp_path / "README.md"
    original_readme = ("[Doc](tests/data/support_status.md) [a](#usage) [b](https://x.org/y)\n"
                       "![i](./img.png) [w](.github/workflows/ci.yml)\n")
    readme_path.write_text(original_readme, encoding="utf-8")
    observed: dict[str, str | None] = {}

    def fake_get_version(*, root: Path) -> str:
        observed["version_readme"] = readme_path.read_text(encoding="utf-8")
        return "0.1.2"

    def fake_build_wheel(wheel_directory: str, config_settings=None,
                         metadata_directory=None) -> str:
        observed["pretend_version"] = os.environ.get("SETUPTOOLS_SCM_PRETEND_VERSION")
        observed["build_readme"] = readme_path.read_text(encoding="utf-8")
        return "emx_tokenizer_cgen-0.1.2-py3-none-any.whl"

    monkeypatch.setattr(build_backend, "README_PATH", readme_path)
    monkeypatch.setattr(build_backend, "get_version", fake_get_version)
    monkeypatch.setattr(build_backend, "_read_git_tag", lambda: None)
    monkeypatch.setattr(build_backend._build_meta, "build_wheel", fake_build_wheel)
    monkeypatch.delenv("SETUPTOOLS_SCM_PRETEND_VERSION", raising=False)

    assert build_backend.build_wheel(str(tmp_path)) == "emx_tokenizer_cgen-0.1.2-py3-none-any.whl"
    assert observed["version_readme"] == original_readme
    assert observed["pretend_version"] == "0.1.2"
    repo = "emmtrix/emx-tokenizer-cgen"
    assert observed["build_readme"] == (
        f"[Doc](https://github.com/{repo}/blob/v0.1.2/tests/data/support_status.md)"
        " [a](#usage) [b](https://x.org/y)\n"
        f"![i](https://raw.githubusercontent.com/{repo}/v0.1.2/img.png)"
        f" [w](https://github.com/{repo}/blob/v0.1.2/.github/workflows/ci.yml)\n")
    assert readme_path.read_text(encoding="utf-8") == original_readme
    assert "SETUPTOOLS_SCM_PRETEND_VERSION" not in os.environ
