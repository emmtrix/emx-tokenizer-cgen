#!/usr/bin/env python3
"""Write ``tests/data/support_status.md``: which models the generator supports.

Usage:
    python tools/fetch_tokenizers.py
    python tools/support_status.py [--base REF] [--accept-regressions]

A model is supported when the generated tokenizer encodes every text of
``tests/data/corpus.py`` to the token ids that Hugging Face ``tokenizers``
recorded in ``tests/data/oracle_results.json`` (``tools/record_oracle.py``).
Next to the result the report lists the pipeline components of every model
(the work still to do) and whether emx-regex-cgen compiles its regexes.
CI regenerates the report: it is committed to a pull request and fails a
push to main when stale.  A model supported in the report of git *REF*
(default ``origin/main``: the base, where this branch left it), or its
chat template rendering all
chats, and not any more: the report is written and the run fails (unless
``--accept-regressions``; CI: the pull request's label
``accept-regressions``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import emx_regex_cgen

import emx_tokenizer_cgen
from emx_tokenizer_cgen.chat.runtime import JSON_FIELDS

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from fetch_tokenizers import (  # noqa: E402
    CHAT_MODELS,
    config_path,
    extra_templates,
    stub_tokenizer,
    template_path,
    tokenizer_path,
)

from emx_tokenizer_cgen.chat import select_template  # noqa: E402

ORACLE = ROOT / "tests" / "data" / "oracle_results.json"
OUT = ROOT / "tests" / "data" / "support_status.md"

# Sections of tokenizer.json and the key of their "Sequence" children.
_SECTIONS = {
    "normalizer": "normalizers",
    "pre_tokenizer": "pretokenizers",
    "post_processor": "processors",
    "decoder": "decoders",
}


def model_type(model: dict) -> str:
    """The model's type; old files leave it out and ``tokenizers`` infers it."""
    if "type" in model:
        return model["type"]
    if "merges" in model:
        return "BPE"
    if isinstance(model.get("vocab"), list):
        return "Unigram"
    if "continuing_subword_prefix" in model:
        return "WordPiece"
    return "WordLevel"


def component_types(node: dict | None, children: str) -> list[str]:
    """The component types of a section, a ``Sequence`` flattened."""
    if not node:
        return []
    if node.get("type") == "Sequence":
        return [t for child in node.get(children, []) for t in component_types(child, children)]
    return [node["type"]]


def regexes(node, out: list[str]) -> list[str]:
    """Every ``{"Regex": ...}`` pattern in a section (Split, Replace)."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "Regex" and isinstance(value, str):
                out.append(value)
            else:
                regexes(value, out)
    elif isinstance(node, list):
        for child in node:
            regexes(child, out)
    return out


def regex_supported(pattern: str) -> bool:
    try:
        emx_regex_cgen.generate(pattern, scan=True, syntax="oniguruma")
    except (emx_regex_cgen.PatternError, ValueError):  # unsupported pattern
        return False
    return True


CFLAGS = ["-std=c99", "-O1", "-Wall", "-Wextra", "-Wshadow", "-pedantic", "-Werror"]


def check(tokenizer: dict, config: dict | None, texts: list[str], expected: dict,
          clean_up_bpe: bool = False) -> None:
    """Raise when the generated tokenizer does not encode *texts* to the
    oracle's ids, does not decode them to its texts or names other special
    token ids: *expected* is the model's entry of the oracle (``ids``,
    ``decoded``, ``decoded_special``, ``stream``, ``stream_special``,
    ``roles``, ``special``), *config* its ``tokenizer_config.json``.

    The check is the generator's contract: generate C code from
    *tokenizer*, compile it with ``gcc -Werror`` and compare its token ids,
    texts and special token constants with the oracle's.  With
    *clean_up_bpe* the decoded texts are those with the clean-up
    (``decoded_cleanup``, ``decoded_special_cleanup``).
    """
    src = emx_tokenizer_cgen.generate(tokenizer, emit_main=True, config=config,
                                      clean_up_bpe=clean_up_bpe)
    if clean_up_bpe:
        expected = {**expected, "decoded": expected["decoded_cleanup"],
                    "decoded_special": expected["decoded_special_cleanup"]}
    with tempfile.TemporaryDirectory() as tmp:
        _check_exe(_compile(src, Path(tmp)), texts, expected)


def _compile(src: str, tmp: Path, flags: list[str] | None = None) -> Path:
    """*src* compiled with gcc in *tmp* (*flags* after CFLAGS): the output;
    also checked with clang (its warnings errors too), if installed."""
    c, exe = tmp / "tok.c", tmp / "tok"
    c.write_text(src, encoding="utf-8")
    cc = subprocess.run(["gcc", *CFLAGS, *(flags or []), "-o", str(exe), str(c)],
                        capture_output=True, text=True)
    if cc.returncode:
        first = (cc.stderr.strip().splitlines() or [f"exit {cc.returncode}"])[0]
        raise RuntimeError(f"gcc: {first}")
    if shutil.which("clang") is not None:
        cl = subprocess.run(["clang", *CFLAGS, *(flags or []), "-fsyntax-only", str(c)],
                            capture_output=True, text=True)
        if cl.returncode:
            first = next((x for x in cl.stderr.splitlines() if "error" in x),
                         f"exit {cl.returncode}")
            raise RuntimeError(f"clang: {first}")
    return exe


def _check_exe(exe: Path, texts: list[str], expected: dict) -> None:
    """:func:`check` of the generated main *exe*."""
    run = subprocess.run([str(exe), "special"], capture_output=True, text=True,
                         check=True)
    lines = [line.split() for line in run.stdout.splitlines()]
    if {r: int(i) for r, i in lines if r != "id"} != expected["roles"]:
        raise AssertionError("special token roles differ")
    if sorted(int(i) for r, i in lines if r == "id") != expected["special"]:
        raise AssertionError("special token ids differ")
    for i, text in enumerate(texts):
        run = subprocess.run([str(exe)], input=text.encode("utf-8"), capture_output=True)
        if run.returncode:
            raise AssertionError(f"text {i}: exit {run.returncode}")
        got, rest = run.stdout.split(b"\n", 1)
        want = expected["ids"][i]
        if [int(v) for v in got.split()] != want:
            raise AssertionError(f"text {i}: ids differ")
        for key in ("decoded", "decoded_special"):
            out, rest = _chunk(rest)
            if out != expected[key][i]:
                raise AssertionError(f"text {i}: {key} differs")
        for key in ("stream", "stream_special"):
            steps = []
            for _ in want:
                out, rest = _chunk(rest)
                steps.append(out or None)  # "" is no text yet
            if steps != expected[key][i]:
                raise AssertionError(f"text {i}: {key} differs")


def chat_input(conv: dict, date: str) -> bytes:
    """A conversation for the generated ``main``'s chat mode: the date of
    strftime_now (*date*, ISO), role, content and reasoning_content of every
    message (chat_add's; -1: left out, as transformers drops a None field),
    its other fields (chat_set's; of JSON_FIELDS chat_set_json's, as JSON),
    the tools as JSON (none: -1)."""
    year, month, day = (int(x) for x in date[:10].split("-"))
    tools = (b"" if conv.get("tools") is None
             else json.dumps(conv["tools"], ensure_ascii=False).encode("utf-8"))
    out = (f"{int(conv['add_generation_prompt'])} {year} {month} {day} "
           f"{len(conv['messages'])} {-1 if conv.get('tools') is None else len(tools)}\n"
           ).encode() + tools
    for msg in conv["messages"]:
        role = msg["role"].encode("utf-8")
        lens, data = [], b""
        for value in (msg.get("content"), msg.get("reasoning_content")):
            lens.append(-1 if value is None else len(value.encode("utf-8")))
            data += b"" if value is None else value.encode("utf-8")
        # (a string field's value no string: left out, the C API takes none)
        more = {k: v for k, v in msg.items()
                if k not in ("role", "content", "reasoning_content") and v is not None
                and (isinstance(v, str) or k in JSON_FIELDS)}
        out += f"{len(role)} {lens[0]} {lens[1]} {len(more)}\n".encode() + role + data
        for name, value in more.items():
            js = name in JSON_FIELDS
            text = (json.dumps(value, ensure_ascii=False) if js else value).encode("utf-8")
            out += (f"{len(name.encode('utf-8'))} {len(text)} {int(js)}\n".encode()
                    + name.encode("utf-8") + text)
    return out


def check_chat(tokenizer: dict, config: dict | None, template: str, chats: list[dict],
               expected: list, date: str) -> int:
    """The number of *chats* the generated ``<prefix>_chat_render`` renders
    as the oracle (*expected*: the model's ``chat``: the prompt, or
    ``{"error": ...}``, where it must fail likewise); a conversation the
    template cannot render (``{"unsupported": ...}``) counts as rendered;
    strftime_now formats *date* (ISO), the oracle's.
    Raises when the template is not supported or the code does not
    compile."""
    src = emx_tokenizer_cgen.generate(tokenizer, emit_main=True, config=config,
                                      chat_template=template)
    with tempfile.TemporaryDirectory() as tmp:
        return _check_chat_exe(_compile(src, Path(tmp)), chats, expected, date)


def _check_chat_exe(exe: Path, chats: list[dict], expected: list, date: str) -> int:
    """:func:`check_chat` of the generated main *exe*."""
    ok = 0
    for conv, want in zip(chats, expected, strict=True):
        if isinstance(want, dict) and "unsupported" in want:
            ok += 1
            continue
        run = subprocess.run([str(exe), "chat"], input=chat_input(conv, date),
                             capture_output=True)
        if run.returncode:
            continue
        size, out = run.stdout.split(b"\n", 1)
        if int(size) == -2:
            ok += isinstance(want, dict)
        elif int(size) >= 0:
            ok += out[:int(size)].decode("utf-8") == want
    return ok


def _chunk(out: bytes) -> tuple[str, bytes]:
    """The text after its length line at the start of *out*, and the rest."""
    size, out = out.split(b"\n", 1)
    if size == b"-2":
        raise AssertionError("stream: invalid prefix")
    return out[:int(size)].decode("utf-8"), out[int(size):]


def _status(model: str, texts: list[str], entry: dict) -> tuple[str, str]:
    tok = json.loads(tokenizer_path(model).read_text(encoding="utf-8"))
    config = json.loads(config_path(model).read_text(encoding="utf-8"))
    try:
        check(tok, config, texts, entry)
        if "decoded_cleanup" in entry:
            check(tok, config, texts, entry, clean_up_bpe=True)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return "❌", f"{type(exc).__name__}: {exc}"
    return "✅", ""


def _chat_status(model: str, chats: list[dict], entry: dict, date: str) -> tuple[str, str]:
    """The report's chat template cell and the reason it is not supported
    (a model of ``chat_models.py``: with the stub tokenizer)."""
    if "chat" not in entry:
        return "–", ""
    tok = stub_tokenizer() if model in CHAT_MODELS \
        else json.loads(tokenizer_path(model).read_text(encoding="utf-8"))
    config = json.loads(config_path(model).read_text(encoding="utf-8"))
    template = select_template(config, template_path(model).read_text(encoding="utf-8"),
                               extra_templates(model))
    try:
        assert template is not None, "no chat template"
        ok = check_chat(tok, config, template, chats, entry["chat"], date)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return "❌", f"{type(exc).__name__}: {exc}"
    if ok < len(chats):
        return f"❌ {ok} of {len(chats)}", "renders other prompts"
    return f"✅ {ok} of {len(chats)}", ""


def _cell(types: list[str]) -> str:
    return ", ".join(types) if types else "–"


# Per model: name, model type, component types per section, regexes
# supported and in all, round trip, special tokens, clean-up, chat template,
# status.
ModelRow = tuple[str, str, dict[str, list[str]], int, int, int, str, str, str, str]


def _tables(md: str) -> list[list[dict[str, str]]]:
    """The tables of report *md*: per table its rows, each by column header."""
    tables, lines = [], [*md.splitlines(), ""]
    start = None
    for k, line in enumerate(lines):
        if line.startswith("|") and start is None:
            start = k
        elif not line.startswith("|") and start is not None:
            cells = [[c.strip() for c in row.strip().strip("|").split("|")]
                     for row in lines[start:k]]
            tables.append([dict(zip(cells[0], row, strict=False)) for row in cells[2:]])
            start = None
    return tables


def regressions(old: str, rows: list[ModelRow], n_texts: int, n_chats: int,
                chat_rows: Sequence[tuple[str, str]] = ()) -> list[str]:
    """What *rows* (the models' results now, of *n_texts* texts and
    *n_chats* chats) and *chat_rows* (of the models of ``chat_models.py``:
    name, chat template cell) lose against *old* (the base's report): a
    model supported, or its chat template rendering all chats (✅), there and
    not now.  Models new or gone are none; a column is compared only when
    the texts (the chats) it is of are as many as in *old* (a data change,
    AGENTS.md: data first, is no loss)."""
    before: dict[str, dict[str, str]] = {}
    same_texts = same_chats = False
    for table in _tables(old):
        for row in table:
            if "Model" in row and "Chat template" in row:  # (a model's table)
                before[row["Model"]] = row
            elif "Texts" in row and "Chats" in row:
                same_texts = row["Texts"] == str(n_texts)
                same_chats = row["Chats"] == str(n_chats)
    lost = []
    for r in rows:
        row = before.get(r[0], {})
        status, chat = row.get("Supported", ""), row.get("Chat template", "")
        if same_texts and status == "✅" and r[-1] != "✅":
            lost.append(f"{r[0]}: supported {status} → {r[-1]}")
        if same_chats and chat.startswith("✅") and not r[-2].startswith("✅"):
            lost.append(f"{r[0]}: chat template {chat} → {r[-2]}")
    for model, cell in chat_rows:
        chat = before.get(model, {}).get("Chat template", "")
        if same_chats and chat.startswith("✅") and not cell.startswith("✅"):
            lost.append(f"{model}: chat template {chat} → {cell}")
    return lost


def base_report(ref: str) -> str:
    """The report committed where this branch left git *ref* (their merge
    base: what the base gained since is no loss of the branch); "": none
    there, or no git."""
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=False)
        except OSError:
            return None
        return out.stdout.decode("utf-8") if out.returncode == 0 else None

    base = (git("merge-base", "HEAD", ref) or "").strip()
    return git("show", f"{base}:tests/data/support_status.md") or "" if base else ""


def chat_model_table(rows: list[tuple[str, str]]) -> list[str]:
    """The table of the models of ``chat_models.py`` (*rows*: name, chat
    template cell)."""
    return ["| Model | Chat template |", "|---|---|",
            *(f"| {model} | {cell} |" for model, cell in rows)]


def model_table(rows: list[ModelRow], n_texts: int) -> list[str]:
    """The table of the models (*rows*: per model its results and
    components, *n_texts* the texts of the round trip): the results right
    of the model, its components after them."""
    md = ["| Model | Supported | Chat template | Round trip | Regexes | Type | Normalizer "
          "| Pre-tokenizer | Post-processor | Decoder | Special tokens | Clean-up |",
          "|---|---|---|---:|---:|---|---|---|---|---|---|---|"]
    for (model, kind, sections, ok_pats, n_pats, round_trip, special, clean, chat,
         status) in rows:
        regex_cell = f"{ok_pats} of {n_pats}" if n_pats else "–"
        md.append(
            f"| {model} | {status} | {chat} | {round_trip} of {n_texts} | {regex_cell} "
            f"| {kind} | {_cell(sections['normalizer'])} "
            f"| {_cell(sections['pre_tokenizer'])} | {_cell(sections['post_processor'])} "
            f"| {_cell(sections['decoder'])} | {special} | {clean} |"
        )
    return md


def _model_status(model: str, texts: list[str], chats: list[dict], entry: dict,
                  date: str) -> tuple[tuple[str, str], tuple[str, str]]:
    """:func:`_status` and :func:`_chat_status` of *model*, the tokenizer's
    texts and the chats checked with one generated main (one gcc run that
    links) where both pass; else each on its own (the reasons as they are).
    The tokenizer without the chat code is still generated and compiled
    (``-O0 -c``: what differs is file-level, e.g. a helper only the chat
    code uses; its functions are those of the main, compiled with CFLAGS)."""
    config = json.loads(config_path(model).read_text(encoding="utf-8"))
    template = None
    if "chat" in entry:
        template = select_template(config, template_path(model).read_text(encoding="utf-8"),
                                   extra_templates(model))
    if template is not None:
        tok = json.loads(tokenizer_path(model).read_text(encoding="utf-8"))
        try:
            src = emx_tokenizer_cgen.generate(tok, emit_main=True, config=config,
                                              chat_template=template)
            plain = emx_tokenizer_cgen.generate(tok, emit_main=True, config=config)
            with tempfile.TemporaryDirectory() as tmp:
                _compile(plain, Path(tmp), ["-O0", "-c"])
                exe = _compile(src, Path(tmp))
                _check_exe(exe, texts, entry)
                ok = _check_chat_exe(exe, chats, entry["chat"], date)
            if "decoded_cleanup" in entry:
                check(tok, config, texts, entry, clean_up_bpe=True)
        except Exception as exc:  # noqa: BLE001 - each on its own: its reason
            print(f"{model}: checked on its own ({type(exc).__name__})", file=sys.stderr)
        else:
            chat = (f"✅ {ok} of {len(chats)}", "") if ok == len(chats) \
                else (f"❌ {ok} of {len(chats)}", "renders other prompts")
            return ("✅", ""), chat
    return _status(model, texts, entry), _chat_status(model, chats, entry, date)


def report_text(md: list[str]) -> str:
    """The report of the lines *md*: runs of blank lines (a section without
    a table before the next heading) collapsed to one."""
    kept = [line for i, line in enumerate(md) if line or i == 0 or md[i - 1]]
    return "\n".join(kept) + "\n"


def main() -> None:
    oracle = json.loads(ORACLE.read_text(encoding="utf-8"))
    texts = oracle["texts"]
    rows: list[ModelRow] = []
    reasons: Counter[str] = Counter()
    components: dict[tuple[str, str], int] = Counter()
    # Generating and compiling takes seconds per model: in parallel.
    with ProcessPoolExecutor() as pool:
        futures = {model: pool.submit(_model_status, model, texts, oracle["chats"], entry,
                                      oracle["date"])
                   for model, entry in oracle["models"].items()}
        chat_futures = {model: pool.submit(_chat_status, model, oracle["chats"], entry,
                                           oracle["date"])
                        for model, entry in oracle.get("chat_models", {}).items()}
        both = {model: f.result() for model, f in futures.items()}
        further = {model: f.result() for model, f in chat_futures.items()}
    chat_rows = [(model, cell) for model, (cell, _) in further.items()]
    further_reasons = Counter(reason for _, reason in further.values() if reason)
    statuses = {model: b[0] for model, b in both.items()}
    chat_statuses = {model: b[1] for model, b in both.items()}
    chat_reasons: Counter[str] = Counter()
    for model, entry in oracle["models"].items():
        path = tokenizer_path(model)
        tok = json.loads(path.read_text(encoding="utf-8"))
        kind = model_type(tok["model"])
        sections = {s: component_types(tok.get(s), c) for s, c in _SECTIONS.items()}
        components[("model", kind)] += 1
        for section, types in sections.items():
            for t in dict.fromkeys(types):
                components[(section, t)] += 1
        pats = list(dict.fromkeys(regexes(tok.get("normalizer"), [])
                                  + regexes(tok.get("pre_tokenizer"), [])))
        ok_pats = sum(regex_supported(p) for p in pats)
        status, reason = statuses[model]
        if reason:
            reasons[reason] += 1
        # The oracle's decode (without special tokens) gives the text back.
        round_trip = sum(d == t for d, t in zip(entry["decoded"], texts, strict=True))
        special = ", ".join(entry["roles"]) or "–"
        if entry["special"]:
            special += f"; {len(entry['special'])}"
        clean = "forced" if "decoded_cleanup" in entry else "–"
        chat, chat_reason = chat_statuses[model]
        if status == "❌" and chat != "–":  # generate fails for the tokenizer
            chat, chat_reason = "❌", "tokenizer not supported"
        if chat_reason:
            chat_reasons[chat_reason] += 1
        rows.append((model, kind, sections, ok_pats, len(pats), round_trip, special, clean,
                     chat, status))

    supported = sum(r[-1] == "✅" for r in rows)
    chat_ok = sum(r[-2].startswith("✅") for r in rows)
    chat_total = sum(r[-2] != "–" for r in rows)
    md = [
        "# Tokenizer support status",
        "",
        "<!-- Generated by tools/support_status.py - do not edit. -->",
        "",
        "A model is supported when the generated tokenizer encodes every text of",
        "[`corpus.py`](corpus.py) to the token ids that the oracle recorded in",
        "[`oracle_results.json`](oracle_results.json), special tokens of the",
        "post-processor included, and decodes the ids to the oracle's texts,",
        "without and with the special tokens, at once and streaming (one id",
        "after the other, as `DecodeStream`), and its constants of the special",
        "token ids are the oracle's.  *Special tokens*: the roles",
        "`tokenizer_config.json` names a token for (a constant each) and the",
        "number of special added tokens (a constant each).  *Clean-up*: the",
        "config asks for transformers' clean-up of `decode`",
        "(`clean_up_tokenization_spaces`), which transformers 5 skips for BPE;",
        "*forced*: checked with `generate(..., clean_up_bpe=True)` as well,",
        "against transformers' `decode` with the clean-up forced.  *Regexes*: the patterns of the",
        "normalizer and the pre-tokenizer that emx-regex-cgen compiles (scan",
        "mode, syntax `oniguruma`).  *Round trip*: the texts the oracle's",
        "`decode` of the ids (without special tokens) gives back unchanged.",
        "*Chat template*: the model has one (`tokenizer_config.json`,",
        "`chat_template.jinja` or `additional_chat_templates/default.jinja`);",
        "the conversations of",
        "[`chat_corpus.py`](chat_corpus.py) whose prompt the generated",
        "`<prefix>_chat_render` (`generate(..., chat_template=...)`) renders as",
        "the oracle (transformers' `apply_chat_template`; where the template",
        "rejects a conversation the C code must fail as well, one it cannot",
        "render counts as rendered); ✅ all of them.  It does not count for",
        "*Supported*.",
        "",
        "| Oracle | emx-regex-cgen | Texts | Chats | Supported | Chat templates | Models |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| `tokenizers {oracle['tokenizers']}`, `transformers {oracle['transformers']}` "
        f"| {version('emx-regex-cgen')} "
        f"| {len(texts)} | {len(oracle['chats'])} | {supported} "
        f"| {chat_ok} of {chat_total} | {len(rows)} |",
        "",
        "## Models",
        "",
        *model_table(rows, len(texts)),
    ]
    md += ["", f"## Not supported ({len(rows) - supported})", ""]
    if reasons:
        md += ["| Reason | Models |", "|---|---:|"]
        md += [f"| `{r}` | {n} |" for r, n in reasons.most_common()]
    md += ["", f"## Chat template not supported ({chat_total - chat_ok})", ""]
    if chat_reasons:
        md += ["| Reason | Models |", "|---|---:|"]
        md += [f"| `{r}` | {n} |" for r, n in chat_reasons.most_common()]
    further_ok = sum(cell.startswith("✅") for _, cell in chat_rows)
    md += [
        "",
        f"## Chat templates of further models ({further_ok} of {len(chat_rows)})",
        "",
        "The models of [`chat_models.py`](chat_models.py): one per distinct chat",
        "template of the most downloaded text-generation models, checked for its",
        "chat template only (as *Chat template* above, with a stub",
        "`tokenizer.json`: byte-level, the special tokens of the config).",
        "",
        *chat_model_table(chat_rows),
    ]
    if further_reasons:
        md += ["", "| Reason | Models |", "|---|---:|"]
        md += [f"| `{r}` | {n} |" for r, n in further_reasons.most_common()]
    md += [
        "",
        "## Components",
        "",
        "How many models use each component type.",
        "",
        "| Section | Type | Models |",
        "|---|---|---:|",
    ]
    order = {s: i for i, s in enumerate(["model", *_SECTIONS])}
    by_section = sorted(components.items(), key=lambda x: (order[x[0][0]], -x[1], x[0][1]))
    for (section, t), n in by_section:
        md.append(f"| {section} | {t} | {n} |")
    OUT.write_text(report_text(md), encoding="utf-8")
    # Support lost against the base's report (this one written all the
    # same): a failure, unless accepted (a model's support dropped on purpose).
    parser = argparse.ArgumentParser(description="Write tests/data/support_status.md.")
    parser.add_argument("--base", default="origin/main",
                        help="the git ref whose report support is not lost against")
    parser.add_argument("--accept-regressions", action="store_true",
                        help="support lost on purpose: no failure")
    args = parser.parse_args()
    ref = args.base
    base = base_report(ref)
    if not base:  # (a clone without the ref: fetch it, or --base)
        print(f"warning: no report at {ref}: support lost not checked", file=sys.stderr)
    lost = regressions(base, rows, len(texts), len(oracle["chats"]), chat_rows)
    if lost and not args.accept_regressions:
        print(f"support lost against {ref} (tests/data/support_status.md; "
              "--accept-regressions to accept):", *lost, sep="\n  ", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
