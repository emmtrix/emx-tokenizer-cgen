"""The chat template: its Jinja, as transformers renders it
(``apply_chat_template``), translated to C.

A compiler in passes:

1. parse (jinja2, under transformers' settings: ``trim_blocks``,
   ``lstrip_blocks``, loop controls, the ``generation`` tag, so the
   whitespace of the text between the tags is the one transformers
   renders);
2. :mod:`.lower`: the syntax tree to the IR (:mod:`.ir`), names resolved
   under Jinja's scoping;
3. :mod:`.analyze`: abstract interpretation, the value every reached
   expression may have (:mod:`.domain`);
4. :mod:`.fold`: constant folding and dead-code elimination from them;
5. :mod:`.emit`: the IR to the body of the C render, with the API of
   :mod:`.runtime`.

What the translation does not know yet raises :class:`TemplateUnsupported`
naming it.  The generated C collects the messages in caller buffers (no
dynamic memory) and renders them on request.
"""

from __future__ import annotations

import re

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension, loopcontrols

from .analyze import analyze, message_fields
from .emit import emit
from .fold import fold
from .ir import TemplateUnsupported
from .lower import PASSED_VARS, SPECIAL_VARS, Lowering
from .runtime import FIELDS, JSON_FIELDS, c_string

__all__ = ["FIELDS", "PASSED_VARS", "SPECIAL_VARS", "TemplateUnsupported", "c_string",
           "select_template", "translate"]


class _Generation(Extension):
    """transformers' ``{% generation %}`` tag: renders its body (it only
    marks the assistant's tokens)."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(lineno)


_ENV = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                          extensions=[_Generation, loopcontrols])


def select_template(config: dict | None, jinja: str | None,
                    extra: dict[str, str] | None = None) -> str | None:
    """The template transformers uses: of the template files, *jinja* (the
    model's ``chat_template.jinja``, if not empty) and *extra*
    (``additional_chat_templates/<name>.jinja``: its ``default`` replacing
    *jinja*), the named ones; without files the config's ``chat_template``
    (a list of named templates, or one, the default).  Of named ones
    ``default``; with ``tool_use`` too, both in one: transformers' choice,
    ``tool_use`` where ``tools`` is not None (see _either; without a
    default, else failing); neither: None."""
    if jinja or extra:
        named = {**({"default": jinja} if jinja else {}), **(extra or {})}
    else:
        template = (config or {}).get("chat_template")
        if not isinstance(template, list):
            return template or None
        named = {t["name"]: t["template"] for t in template}
    default, tool_use = named.get("default"), named.get("tool_use")
    if tool_use:  # (no default: transformers' error without tools)
        return _either(tool_use, default or
                       "{{ raise_exception('no default chat template') }}")
    return default or None


def _either(tool_use: str, default: str) -> str:
    """One template rendering *tool_use* where ``tools`` is not None, else
    *default*, each as on its own: its one trailing new line dropped (Jinja's
    keep_trailing_newline false), the tags before it ending a line (its
    first line a line's start: trim_blocks drops the new line after them,
    lstrip_blocks strips blanks before a tag on it), the tags after it not
    stripping blanks before them (``{%+``)."""
    def body(t: str) -> str:
        return re.sub(r"(\r\n|\r|\n)\Z", "", t)
    return (f"{{% if tools is not none %}}\n{body(tool_use)}{{%+ else %}}\n{body(default)}"
            "{%+ endif %}")


def translate(prefix: str, template: str, config: dict | None) -> str:
    """C code rendering *template* (Jinja) as transformers does, the
    special tokens from *config* (``tokenizer_config.json``).  Raises
    :class:`TemplateUnsupported`; of a string the C gets with a lone
    surrogate (Python's, not UTF-8: an escape of a literal, the template's
    text, a special token) too."""
    try:
        return _translate(prefix, template, config)
    except UnicodeEncodeError as e:
        raise TemplateUnsupported("a string with a lone surrogate (not UTF-8)") from e


def _translate(prefix: str, template: str, config: dict | None) -> str:
    """See translate."""
    try:
        ast = _ENV.parse(template)
        # (Jinja compiles the template first: an error of its code
        # generator, e.g. a parameter caller without a default the body
        # reads, fails every render; a tree of its own, the compiler's
        # optimizer changes its nodes; Python's compile of the code too:
        # its limits, e.g. 21 nested loops)
        _ENV.compile(template)
    except (jinja2.TemplateSyntaxError, SyntaxError, RecursionError, AssertionError) as e:
        # (AssertionError: Jinja's compiler, e.g. a name of a block's filter
        # unknown to its frame)
        raise TemplateUnsupported(f"syntax error: {e}") from e
    # The template's reads of the tools or of the JSON fields (tool_calls)
    # not translated: translated as if none were passed (tools none, the
    # fields undefined), rendering with them fails.  Both kept first, then
    # the tools, then the JSON fields.
    why, last = None, None
    for tools, json in ((True, True), (True, False), (False, True), (False, False)):
        stmts = Lowering(config, tools=tools).lower(ast)
        fields = message_fields(stmts)  # of a message, those the C API sets
        refused = () if json else tuple(f for f in fields if f in JSON_FIELDS)
        if not json and not refused:  # (none read: as tried before)
            continue
        fields = tuple(f for f in fields if f not in refused)
        try:
            values, mixed = analyze(stmts, fields)
            return emit(prefix, fold(stmts, values), values, fields,
                        no_tools=None if tools else why, refused=refused, why=why,
                        mixed=mixed)
        except TemplateUnsupported as e:
            if why is None:
                why = str(e)
            last = e
    assert last is not None  # (the first try is always made)
    raise last
