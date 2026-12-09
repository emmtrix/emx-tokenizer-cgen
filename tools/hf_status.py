#!/usr/bin/env python3
"""Write ``docs/hf_status.md``: the generator on the most downloaded models.

Usage:
    pip install -e ".[oracle]"
    python tools/hf_status.py [--top 500] [--cache DIR] [--jobs N]

Run by hand, not in CI.  Lists the *top* text-generation models of Hugging
Face by downloads (each at its revision of that moment), downloads their
``tokenizer.json``, ``tokenizer_config.json`` and chat templates to
*cache* (default ``~/.cache/emx-tokenizer-cgen/hf_status``: nothing of it
is committed) and checks every model as ``tools/support_status.py`` does,
against ``tokenizers`` and ``transformers`` run here
(``tools/record_oracle.py``):

* *Tokenizer*: the generated tokenizer encodes the texts of
  ``tests/data/corpus.py`` to the ids of ``tokenizers``, decodes them to
  its texts (at once and streaming) and names its special token ids;
  ``–`` without a ``tokenizer.json`` (e.g. a GGUF repository).
* *Chat template*: the generated ``<prefix>_chat_render`` (with the stub
  tokenizer, the special tokens of the config) renders the conversations
  of ``tests/data/chat_corpus.py`` as ``apply_chat_template``; ``–``
  without a chat template.

A gated model (``🔒``) is not downloaded.  Files of the same content are
checked once.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests" / "data"))
from fetch_tokenizers import _get, stub_tokenizer  # noqa: E402

OUT = ROOT / "docs" / "hf_status.md"
CACHE = Path.home() / ".cache" / "emx-tokenizer-cgen" / "hf_status"
_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


@dataclass(frozen=True)
class Row:
    """A model of the page: its rank by downloads, name, revision,
    downloads, and per check (tokenizer, chat template) its cell and the
    reason it fails."""

    rank: int
    model: str
    revision: str
    downloads: int
    tokenizer: str
    tokenizer_reason: str
    chat: str
    chat_reason: str


def fetch_model(model: str, revision: str, cache: Path, gated: bool = False) -> Path | None:
    """The directory of *model*'s files at *revision* in *cache* (a file
    the model lacks left out), downloaded once; ``None`` of a *gated*
    model."""
    if gated:
        return None
    d = cache / "models" / f"{model.replace('/', '__')}@{revision}"
    done = d / ".done"
    if done.exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    for name in _FILES:
        data = _get(f"{model}/resolve/{revision}/{name}", missing=b"")
        if data:
            (d / name).write_bytes(data)
    tree = f"api/models/{model}/tree/{revision}/additional_chat_templates"
    for f in json.loads(_get(tree, missing=b"[]") or b"[]"):
        if f.get("type") == "file" and f["path"].endswith(".jinja"):
            data = _get(f"{model}/resolve/{revision}/{f['path']}", missing=b"")
            (d / "additional_chat_templates").mkdir(exist_ok=True)
            (d / f["path"]).write_bytes(data)
    done.write_text("")
    return d


def _config(d: Path) -> dict | None:
    path = d / "tokenizer_config.json"
    if not path.exists():
        return None
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return config if isinstance(config, dict) else None


def _reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"[:200]


def tokenizer_status(d: Path) -> tuple[str, str]:
    """The tokenizer cell of the model in *d* and the reason it fails."""
    import record_oracle
    import support_status

    path = d / "tokenizer.json"
    if not path.exists():
        return "–", ""
    config = _config(d)
    try:
        entry = record_oracle.tokenizer_entry(path, config)
    except Exception as exc:  # noqa: BLE001 - tokenizers cannot read it
        return "–", "tokenizers: " + _reason(exc)
    tok = json.loads(path.read_text(encoding="utf-8"))
    try:
        support_status.check(tok, config, record_oracle.TEXTS, entry)
        if "decoded_cleanup" in entry:
            support_status.check(tok, config, record_oracle.TEXTS, entry, clean_up_bpe=True)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return "❌", _reason(exc)
    return "✅", ""


def chat_status(d: Path) -> tuple[str, str]:
    """The chat template cell of the model in *d* and the reason it fails:
    its config and templates with the stub tokenizer."""
    import record_oracle
    import support_status

    from emx_tokenizer_cgen.chat import select_template

    config = _config(d)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "tokenizer.json").write_text(json.dumps(stub_tokenizer()))
        if config is not None:
            (t / "tokenizer_config.json").write_text(json.dumps(config))
        for p in [d / "chat_template.jinja", *(d / "additional_chat_templates").glob("*.jinja")]:
            if p.exists() and p.stat().st_size:
                (t / p.relative_to(d)).parent.mkdir(exist_ok=True)
                (t / p.relative_to(d)).write_bytes(p.read_bytes())
        try:
            expected = record_oracle.render_chats(t, fast=True)
        except Exception as exc:  # noqa: BLE001 - transformers cannot load it
            return "–", "transformers: " + _reason(exc)
    if expected is None:
        return "–", ""
    main = d / "chat_template.jinja"
    extras = {p.stem: p.read_text(encoding="utf-8")
              for p in sorted((d / "additional_chat_templates").glob("*.jinja"))}
    template = select_template(config, main.read_text(encoding="utf-8")
                               if main.exists() else None, extras)
    chats = record_oracle.CHATS
    try:
        assert template is not None, "no chat template"
        ok = support_status.check_chat(stub_tokenizer(), config, template, chats, expected,
                                       record_oracle.DATE.isoformat())
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return "❌", _reason(exc)
    if ok < len(chats):
        return f"❌ {ok} of {len(chats)}", "renders other prompts"
    return f"✅ {ok} of {len(chats)}", ""


def model_status(d: Path) -> tuple[tuple[str, str], tuple[str, str]]:
    """:func:`tokenizer_status` and :func:`chat_status` of *d*."""
    import record_oracle
    import transformers.utils.chat_template_utils as chat_template_utils

    setattr(chat_template_utils, "datetime", record_oracle._FixedDate)  # strftime_now: DATE
    return tokenizer_status(d), chat_status(d)


def _digest(d: Path) -> str:
    """The digest of the files of *d*: the same, the same status."""
    h = hashlib.sha256()
    for p in sorted(x for x in d.rglob("*") if x.is_file() and x.name != ".done"):
        h.update(p.relative_to(d).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def page(rows: Sequence[Row], meta: dict[str, str | int]) -> str:
    """The page of *rows* (*meta*: ``date`` of the list, ``top``, the
    ``tokenizers`` and ``transformers`` versions, the generator's
    ``commit``)."""
    rows = sorted(rows, key=lambda r: r.rank)
    gated = sum(r.tokenizer == "🔒" for r in rows)
    with_tok = [r for r in rows if r.tokenizer not in ("–", "🔒")]
    with_chat = [r for r in rows if r.chat not in ("–", "🔒")]
    tok_ok = sum(r.tokenizer == "✅" for r in with_tok)
    chat_ok = sum(r.chat.startswith("✅") for r in with_chat)
    md = ["# Hugging Face model status", "",
          "<!-- Generated by tools/hf_status.py (run by hand) - do not edit. -->", "",
          f"The {meta['top']} most downloaded text-generation models of Hugging Face"
          f" on {meta['date']}, each at its revision of then, checked as"
          " [`support_status.md`](../tests/data/support_status.md) checks its models:"
          f" against `tokenizers {meta['tokenizers']}` and"
          f" `transformers {meta['transformers']}`, with the generator of commit"
          f" `{meta['commit']}`.  *Tokenizer*: the texts of the corpus encoded,"
          " decoded (at once and streaming) as `tokenizers`, the special token ids;"
          " – without a `tokenizer.json`.  *Chat template*: the conversations of the"
          " chat corpus rendered as `apply_chat_template`; – without one.  🔒: gated,"
          " not checked.", "",
          "| Models | Gated | Tokenizer | Chat template |", "|---:|---:|---:|---:|",
          f"| {len(rows)} | {gated} | {tok_ok} of {len(with_tok)} |"
          f" {chat_ok} of {len(with_chat)} |", ""]
    for title, reasons in (
            ("Tokenizer not supported", Counter(r.tokenizer_reason for r in with_tok
                                                if r.tokenizer != "✅")),
            ("Chat template not supported", Counter(r.chat_reason for r in with_chat
                                                    if not r.chat.startswith("✅")))):
        md += [f"## {title} ({sum(reasons.values())})", ""]
        if reasons:
            md += ["| Models | Reason |", "|---:|---|"]
            md += [f"| {n} | {_cell(reason)} |"
                   for reason, n in sorted(reasons.items(), key=lambda x: (-x[1], x[0]))]
            md.append("")
    md += ["## Models", "", "| Rank | Model | Downloads | Tokenizer | Chat template |",
           "|---:|---|---:|---|---|"]
    md += [f"| {r.rank} | [{r.model}](https://huggingface.co/{r.model}) | {r.downloads} |"
           f" {r.tokenizer} | {r.chat} |" for r in rows]
    return "\n".join(md) + "\n"


def list_models(top: int, cache: Path) -> tuple[str, list[dict]]:
    """The date and the *top* text-generation models by downloads (``id``,
    ``sha``, ``downloads``, ``gated``), listed once a day (the cache)."""
    from huggingface_hub import HfApi

    date = datetime.date.today().isoformat()
    path = cache / f"list_{top}_{date}.json"
    if not path.exists():
        models = HfApi().list_models(pipeline_tag="text-generation", sort="downloads",
                                     limit=top, expand=["sha", "downloads", "gated"])
        cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([{"id": m.id, "sha": m.sha, "downloads": m.downloads,
                                     "gated": bool(m.gated)} for m in models]))
    return date, json.loads(path.read_text())


def main(argv: Sequence[str] | None = None) -> None:
    import record_oracle

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args(argv)
    date, models = list_models(args.top, args.cache)
    dirs = {m["id"]: fetch_model(m["id"], m["sha"], args.cache, m["gated"]) for m in models}
    digests: dict[str, str] = {}
    first: dict[str, Path] = {}
    for model, d in dirs.items():
        if d is not None:
            digests[model] = _digest(d)
            first.setdefault(digests[model], d)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {digest: pool.submit(model_status, d) for digest, d in first.items()}
        status = {digest: f.result() for digest, f in futures.items()}
    rows = []
    for rank, m in enumerate(models, 1):
        (tok, tok_reason), (chat, chat_reason) = status[digests[m["id"]]] \
            if m["id"] in digests else (("🔒", "gated"), ("🔒", "gated"))
        rows.append(Row(rank, m["id"], m["sha"], m["downloads"], tok, tok_reason, chat,
                        chat_reason))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(page(rows, {"date": date, "top": args.top, "commit": commit,
                               "tokenizers": record_oracle.TOKENIZERS_VERSION,
                               "transformers": record_oracle.TRANSFORMERS_VERSION}),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
