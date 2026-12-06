"""The build backend: setuptools', the README's relative links made
absolute at the release tag (PyPI's project page), the version pinned
(as emx-regex-cgen's)."""
from __future__ import annotations

import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from setuptools import build_meta as _build_meta
from setuptools_scm import get_version

README_PATH = Path(__file__).resolve().parent / "README.md"
REPO = "emmtrix/emx-tokenizer-cgen"
REPO_URL = f"https://github.com/{REPO}"

MARKDOWN_LINK_PATTERN = re.compile(r"(!?\[[^\]]*])\(([^)]+)\)")


def _read_git_tag() -> str | None:
    try:
        result = subprocess.run(
            ["git", "describe", "--tags", "--exact-match"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _resolve_release_tag() -> str:
    tag = _read_git_tag()
    if tag:
        return tag

    version = get_version(root=Path(__file__).resolve().parent)
    if "+" in version:
        return "main"
    if version.startswith("v"):
        return version
    return f"v{version}"


def _is_relative_link(url: str) -> bool:
    if url.startswith("#"):
        return False
    parsed = urlsplit(url)
    if parsed.scheme or parsed.netloc:
        return False
    return True


def _build_absolute_url(url: str, is_image: bool, tag: str) -> str:
    parsed = urlsplit(url)
    path = parsed.path
    while path.startswith("./"):
        path = path[2:]
    if is_image:
        base = f"https://raw.githubusercontent.com/{REPO}/{tag}/"
    else:
        base = f"{REPO_URL}/blob/{tag}/"
    absolute = f"{base}{path}"
    if parsed.query:
        absolute = f"{absolute}?{parsed.query}"
    if parsed.fragment:
        absolute = f"{absolute}#{parsed.fragment}"
    return absolute


def _render_pypi_readme(readme_text: str) -> str:
    tag = _resolve_release_tag()

    def replace_link(match: re.Match[str]) -> str:
        label = match.group(1)
        target = match.group(2).strip()
        parts = target.split(maxsplit=1)
        url = parts[0]
        title = f" {parts[1]}" if len(parts) > 1 else ""
        if not _is_relative_link(url):
            return match.group(0)
        absolute = _build_absolute_url(url, label.startswith("!"), tag)
        return f"{label}({absolute}{title})"

    return MARKDOWN_LINK_PATTERN.sub(replace_link, readme_text)


def _current_build_version() -> str:
    version = get_version(root=Path(__file__).resolve().parent)
    return version.removeprefix("v")


@contextmanager
def _pinned_build_version():
    env_var = "SETUPTOOLS_SCM_PRETEND_VERSION"
    original = os.environ.get(env_var)
    os.environ[env_var] = _current_build_version()
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(env_var, None)
        else:
            os.environ[env_var] = original


@contextmanager
def _temporary_pypi_readme():
    original = README_PATH.read_text(encoding="utf-8")
    updated = _render_pypi_readme(original)
    if updated != original:
        README_PATH.write_text(updated, encoding="utf-8")
    try:
        yield
    finally:
        if README_PATH.read_text(encoding="utf-8") != original:
            README_PATH.write_text(original, encoding="utf-8")


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    with _pinned_build_version(), _temporary_pypi_readme():
        return _build_meta.build_wheel(
            wheel_directory,
            config_settings=config_settings,
            metadata_directory=metadata_directory,
        )


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    return _build_meta.build_editable(
        wheel_directory,
        config_settings=config_settings,
        metadata_directory=metadata_directory,
    )


def build_sdist(sdist_directory, config_settings=None):
    with _pinned_build_version(), _temporary_pypi_readme():
        return _build_meta.build_sdist(sdist_directory, config_settings=config_settings)


def get_requires_for_build_wheel(config_settings=None):
    return _build_meta.get_requires_for_build_wheel(config_settings=config_settings)


def get_requires_for_build_editable(config_settings=None):
    return _build_meta.get_requires_for_build_editable(config_settings=config_settings)


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    with _pinned_build_version(), _temporary_pypi_readme():
        return _build_meta.prepare_metadata_for_build_wheel(
            metadata_directory, config_settings=config_settings
        )


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    return _build_meta.prepare_metadata_for_build_editable(
        metadata_directory, config_settings=config_settings
    )
