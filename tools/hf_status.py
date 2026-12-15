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

A gated model is downloaded with a Hugging Face token (``HF_TOKEN``, else
the one of ``hf auth login``) where its terms are accepted, else not
(``🔒``).  Files of the same content are checked once.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import signal
import subprocess
import sys
import tempfile
import urllib.error
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests" / "data"))
from fetch_tokenizers import _get, _token, stub_tokenizer  # noqa: E402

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


def _download(model: str, revision: str) -> dict[str, bytes]:
    """*model*'s files at *revision* (a file the model lacks left out),
    by their paths."""
    files = {}
    for name in _FILES:
        data = _get(f"{model}/resolve/{revision}/{name}", missing=b"")
        if data:
            files[name] = data
    tree = f"api/models/{model}/tree/{revision}/additional_chat_templates"
    for f in json.loads(_get(tree, missing=b"[]") or b"[]"):
        if f.get("type") == "file" and f["path"].endswith(".jinja"):
            files[f["path"]] = _get(f"{model}/resolve/{revision}/{f['path']}", missing=b"")
    return files


def fetch_model(model: str, revision: str, cache: Path, gated: bool = False) -> Path | None:
    """The directory of *model*'s files at *revision* in *cache* (a file
    the model lacks left out), downloaded once; ``None`` of a *gated*
    model without a token (:func:`_token`) or refused with it (its terms
    not accepted)."""
    if gated and _token() is None:
        return None
    d = cache / "models" / f"{model.replace('/', '__')}@{revision}"
    done = d / ".done"
    if done.exists():
        return d
    try:
        files = _download(model, revision)
    except urllib.error.HTTPError as exc:
        if gated and exc.code in (401, 403):  # (its terms not accepted)
            return None
        raise
    d.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():  # (all downloaded: nothing kept of one refused)
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(data)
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
        return "❌", "tokenizers: " + _reason(exc)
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
        if not (config or {}).get("chat_template") and not any(
                p.suffix == ".jinja" for p in t.rglob("*")):
            return "–", ""  # (no template: transformers need not load it)
        try:
            expected = record_oracle.render_chats(t, fast=True)
        except Exception as exc:  # noqa: BLE001 - transformers cannot load it
            return "❌", "transformers: " + _reason(exc)
    if expected is None:
        return "–", ""
    main = d / "chat_template.jinja"
    extras = {p.stem: p.read_text(encoding="utf-8")
              for p in sorted((d / "additional_chat_templates").glob("*.jinja"))
              if p.stat().st_size}  # (empty: none, as transformers sees them)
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


def guarded(d: Path, timeout: int = 1800) -> tuple[tuple[str, str], tuple[str, str]]:
    """:func:`model_status` of *d*; where it raises (also a
    ``BaseException``: pyo3's ``PanicException``) or runs longer than
    *timeout* seconds (``SIGALRM``: a subprocess running is killed; a
    native call, e.g. of tokenizers, is interrupted only where it returns)
    its reason for both cells."""
    def alarm(signum, frame):
        raise _Timeout

    old = signal.signal(signal.SIGALRM, alarm)
    signal.alarm(timeout)
    try:
        return model_status(d)
    except _Timeout:
        return ("❌", "timeout"), ("❌", "timeout")
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # noqa: BLE001 - reported, not raised
        return ("❌", _reason(exc)), ("❌", _reason(exc))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


class _Timeout(BaseException):  # (past the checks' except Exception)
    pass


Status = tuple[tuple[str, str], tuple[str, str]]


def statuses(first: dict[str, Path], cache: Path, jobs: int | None, key: str) -> dict[str, Status]:
    """The status of the files of every digest of *first* (its directory),
    each kept in *cache* under the digest and *key* (the generator and the
    oracle; a timeout, depending on the load, not): a run broken off goes on
    where it stopped.  A worker dying (``BrokenProcessPool``: every check
    not done fails with it) ends the run."""
    cache.mkdir(parents=True, exist_ok=True)
    out: dict[str, Status] = {}
    todo = {}
    for digest, d in first.items():
        path = cache / f"{digest}_{key}.json"
        try:
            tok, chat = json.loads(path.read_text(encoding="utf-8"))
            out[digest] = (tok[0], tok[1]), (chat[0], chat[1])
        except (OSError, ValueError):  # none yet, or cut short
            todo[digest] = d
    with ProcessPoolExecutor(jobs) as pool:
        futures = {pool.submit(guarded, d): digest for digest, d in todo.items()}
        for f in as_completed(futures):
            digest = futures[f]
            out[digest] = f.result()
            if "timeout" in (out[digest][0][1], out[digest][1][1]):
                continue
            path = cache / f"{digest}_{key}.json"
            path.with_suffix(".part").write_text(json.dumps(out[digest]), encoding="utf-8")
            path.with_suffix(".part").replace(path)
    return out


def _key() -> str:
    """The key of a status: the generator's sources, this tool's, the
    corpora, the versions of the oracle, emx-regex-cgen, jinja2 and gcc."""
    import jinja2
    import record_oracle

    gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout
    h = hashlib.sha256(f"{record_oracle.TOKENIZERS_VERSION} "
                       f"{record_oracle.TRANSFORMERS_VERSION} {version('emx-regex-cgen')} "
                       f"{jinja2.__version__} {gcc.splitlines()[:1]}".encode())
    for p in sorted([*(ROOT / "src").rglob("*.py"), *(ROOT / "tools").glob("*.py"),
                     *(ROOT / "tests" / "data").glob("*.py")]):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def check_versions() -> None:
    """Exit where ``tokenizers`` or ``transformers`` is not the version the
    page names (``record_oracle``'s)."""
    import record_oracle
    import tokenizers
    import transformers

    for name, have, want in (("tokenizers", tokenizers.__version__,
                              record_oracle.TOKENIZERS_VERSION),
                             ("transformers", transformers.__version__,
                              record_oracle.TRANSFORMERS_VERSION)):
        if have != want:
            sys.exit(f"{name} {want} expected, {have} installed")


def fetch(model: str, revision: str, cache: Path, gated: bool) -> Path | str:
    """:func:`fetch_model`, or the reason the model is not checked (gated,
    a download failing)."""
    try:
        d = fetch_model(model, revision, cache, gated)
    except Exception as exc:  # noqa: BLE001 - not checked, the run goes on
        return "download: " + _reason(exc)
    return "gated" if d is None else d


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
    unchecked = [r for r in rows if r.tokenizer == "🔒"]
    with_tok = [r for r in rows if r.tokenizer not in ("–", "🔒")]
    with_chat = [r for r in rows if r.chat not in ("–", "🔒")]
    tok_ok = sum(r.tokenizer == "✅" for r in with_tok)
    chat_ok = sum(r.chat.startswith("✅") for r in with_chat)
    md = ["# Hugging Face model status", "",
          "<!-- Generated by tools/hf_status.py (run by hand) - do not edit. -->", "",
          f"The {len(rows)} most downloaded text-generation models of Hugging Face"
          f" on {meta['date']}, each at its revision of then, checked as"
          " [`support_status.md`](../tests/data/support_status.md) checks its models:"
          f" against `tokenizers {meta['tokenizers']}` and"
          f" `transformers {meta['transformers']}`, with the generator of commit"
          f" `{meta['commit']}`.  *Tokenizer*: the texts of the corpus encoded,"
          " decoded (at once and streaming) as `tokenizers`, the special token ids;"
          " – without a `tokenizer.json`.  *Chat template*: the conversations of the"
          " chat corpus rendered as `apply_chat_template`; – without one.  🔒: not"
          " checked (gated: its terms not accepted, a download failing).", "",
          "| Models | Not checked | Tokenizer | Chat template |", "|---:|---:|---:|---:|",
          f"| {len(rows)} | {len(unchecked)} | {tok_ok} of {len(with_tok)} |"
          f" {chat_ok} of {len(with_chat)} |", ""]
    for title, reasons in (
            ("Not checked", Counter(r.tokenizer_reason for r in unchecked)),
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


def _commit() -> str:
    """The generator's commit, ``-dirty`` with changes of tracked files but
    the page's."""
    def git(*a: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    # (8 hex digits: git's --short varies by the clone, core.abbrev)
    head = git("rev-parse", "HEAD").stdout.strip()[:8] or "unknown"
    dirty = git("diff", "--quiet", "HEAD", "--", ".", ":(exclude)docs/hf_status.md")
    return head + ("-dirty" if dirty.returncode == 1 else "")


def main(argv: Sequence[str] | None = None) -> None:
    import record_oracle

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args(argv)
    check_versions()
    date, models = list_models(args.top, args.cache)
    dirs = {m["id"]: fetch(m["id"], m["sha"], args.cache, m["gated"]) for m in models}
    digests: dict[str, str] = {}
    first: dict[str, Path] = {}
    for model, d in dirs.items():
        if isinstance(d, Path):
            digests[model] = _digest(d)
            first.setdefault(digests[model], d)
    status = statuses(first, args.cache / "status", args.jobs, _key())
    rows = []
    for rank, m in enumerate(models, 1):
        d = dirs[m["id"]]
        (tok, tok_reason), (chat, chat_reason) = status[digests[m["id"]]] \
            if isinstance(d, Path) else (("🔒", d), ("🔒", d))
        rows.append(Row(rank, m["id"], m["sha"], m["downloads"], tok, tok_reason, chat,
                        chat_reason))
    commit = _commit()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(page(rows, {"date": date, "top": args.top, "commit": commit,
                               "tokenizers": record_oracle.TOKENIZERS_VERSION,
                               "transformers": record_oracle.TRANSFORMERS_VERSION}),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
