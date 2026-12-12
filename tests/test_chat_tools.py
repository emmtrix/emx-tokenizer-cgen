"""The tools of a chat template (a JSON text per render call): the C
render checked against Jinja's (transformers' environment)."""

from __future__ import annotations

import json
import shutil

import pytest
from test_chat_differential import _reference
from test_generator import chat  # noqa: F401  (the fixture)

from emx_tokenizer_cgen import UnsupportedError

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

_WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather in a city.\nUse \"°C\".",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "The city"},
        "days": {"type": "integer", "minimum": 0, "maximum": 14, "default": 1.50}},
        "required": ["city"]}}}
_TIME = {"type": "function", "function": {"name": "now", "parameters": {},
                                          "strict": True, "tags": [], "x": None}}
_TOOLS = [_WEATHER, _TIME]
_MSGS = [("user", "Hi")]


def _same(chat, template, tools_list, messages=_MSGS, agp=False):  # noqa: F811  (the fixture)
    """The C render of *template* is Jinja's, per tools in *tools_list*."""
    render = chat(template)
    for tools in tools_list:
        assert render(messages, agp=agp, tools=tools) == _reference(
            template, messages, agp, tools), (template, tools)


@pytest.mark.parametrize("template", [
    "{{ tools | tojson }}",
    "{{ tools | tojson(indent=2) }}",
    "{{ tools | tojson(indent=4) }}",
    "{{ tools | tojson(ensure_ascii=True) }}",
    "{{ tools | tojson(indent=0) }}",
    "{% for t in tools %}{{ t | tojson(indent=2) }}\n{% endfor %}",
    "{% for t in tools %}{{ t.function.parameters | tojson }}|{% endfor %}",
    "{% set s = tools | tojson(indent=2) %}{{ s }}{{ s == '[]' }}",
    "{{ 'x' + tools | tojson + 'y' }}",
])
def test_tools_tojson(chat, template):  # noqa: F811  (the fixture)
    _same(chat, template, [_TOOLS, [], [{}], [[], {}, [[]]], [_TIME]])


def test_tools_tojson_values(chat):  # noqa: F811  (the fixture)
    # Python's json.dumps of strings, numbers, true, false, null.
    values = ["\"\\\n\t\r\b\f\u0001\u007f", "é€😀", " ", -0, 0, 12345678901234567890,
              1.5, 1.50, 0.0001, 0.1, -2.0, 123456789012345.0, True, False, None]
    _same(chat, "{{ tools | tojson }}|{{ tools | tojson(ensure_ascii=True, indent=1) }}",
          [values, [{"a": v} for v in values]])


@pytest.mark.parametrize("template", [
    "{% for t in tools %}[{{ t.function.name }}|{{ t['type'] }}|{{ t.function.description }}]"
    "{% endfor %}",
    "{% for t in tools %}{{ t.function.parameters.properties.days.default }}"
    "{{ t.function.strict }}{{ t.function.x }}{{ t.function.nothing }}{% endfor %}",
    "{% for t in tools %}{{ loop.index == 2 }}{{ loop.first }}{{ loop.last }}"
    "{{ loop.revindex0 == 0 }}{% endfor %}",
    "{% for t in tools %}{% for k in t.function %}{{ k }},{% endfor %};{% endfor %}",
    "{% for t in tools %}{% for r in t.function.parameters.required %}{{ r }}{% endfor %}"
    "{% endfor %}",
    "{{ tools[0].function.name }}{{ tools[1]['function']['name'] }}",
    "{% for t in tools %}{% if 'parameters' in t.function %}P{% endif %}"
    "{% if 'x' not in t.function %}N{% endif %}{% endfor %}",
    "{% for t in tools %}{{ t.function.name == 'now' }}{{ t.type != 'function' }}{% endfor %}",
    "{% for t in tools %}{% set f = t.function %}{{ f.name }}{% if f.description %}d{% endif %}"
    "{% endfor %}",
    "{% if tools %}T{% endif %}{% if tools is none %}N{% endif %}{% if tools is defined %}D"
    "{% endif %}",
    "{% for t in tools %}{{ t.function.description is string }}{{ t is mapping }}"
    "{{ t.function.tags is iterable }}{{ t.function.x is none }}"
    "{{ t.function.y is defined }}{% endfor %}",
    "{% for t in tools %}{{ t.function.tags | length == 0 }}{{ t | length > 1 }}"
    "{% if t.function.tags %}t{% endif %}{% if t.function.parameters %}p{% endif %}"
    "{% endfor %}{{ tools | length == 2 }}",
    "{% for t in tools %}{{ t.function.name + '!' }}{{ '<' + t.type + '>' }}{% endfor %}",
])
def test_tools_read(chat, template):  # noqa: F811  (the fixture)
    _same(chat, template, [_TOOLS, [_TIME], []])


def test_tools_none(chat):  # noqa: F811  (the fixture)
    # No tools (NULL): none, as transformers passes.
    _same(chat, "{{ tools is none }}{{ tools | tojson }}{% if not tools %}n{% endif %}", [None])
    assert chat("{{ tools }}")(_MSGS) == "None"


@pytest.mark.parametrize("tools", [
    "", "[", "{}", "1", "[1e400]", "[1E-400]", "[1e]", "[1e+]", "[1.5e23]",
    "[01]", "[1.]", "[.5]", "[+1]", "[1,]", "[,]",
    '[{"a":1,"a":2}]', '["\\ud800"]', '["\\udc00"]', '["\\x"]', '["\x01"]', "[nul]",
    "[] x", "[[" * 65 + "]]" * 65, "[0.1234567890123456]", "[-1e309]", "[1e-308]",
    "[10000000000000001.0]", "[1.2345678901234567e-20]",
    "[" + "1" * 4301 + "]", b'["\xff"]', b'["\xc0\x80"]',
    "[{" + ",".join(f'"k{i}": 0' for i in range(4097)) + "}]",  # (4096 keys at most)
    b'["\xed\xa0\x80"]',
])
def test_tools_invalid(chat, tools):  # noqa: F811  (the fixture)
    # JSON the render does not take: the template's error.
    render = chat("{{ tools | tojson }}")
    assert render(_MSGS, tools=tools) == -2
    assert render(_MSGS, tools="[" + "[" * 63 + "]" * 63 + ", 0.000100, 1234567890123450.0"
                  "]") == _reference("{{ tools | tojson }}", _MSGS, False, json.loads(
                      "[" + "[" * 63 + "]" * 63 + ", 0.0001, 1234567890123450.0]"))


def test_tools_errors(chat):  # noqa: F811  (the fixture)
    # Python's errors: the template's error (a for over a bool, its length,
    # an attribute of undefined).
    for template in ("{% for x in tools[0].function.strict %}{% endfor %}",
                     "{{ tools[1].function.strict | length }}", "{{ tools[5].x.y }}",
                     "{{ tools[0].function.name.x.y }}"):
        _same(chat, template, [_TOOLS])
    # Two numbers or bools compared: by their value (1 == 1.0, True == 1,
    # 0.5 == 0.50, -0.0 == 0); a container with a scalar never equal; two
    # containers deep, by their items (docs: Comparisons).
    template = "{{ tools[0].a == tools[0].b }}{{ tools[0].a != tools[0].b }}"
    render = chat(template)
    for text in ('[{"a": 1, "b": 1.0}]', '[{"a": true, "b": 1}]', '[{"a": 1.0, "b": true}]',
                 '[{"a": false, "b": -0.0}]', '[{"a": 0.5, "b": 0.50}]', '[{"a": 0.5, "b": 0.05}]',
                 '[{"a": -1.5, "b": 1.5}]', '[{"a": 12.25, "b": 12.250}]', '[{"a": 10, "b": 1.0}]',
                 '[{"a": true, "b": false}]', '[{"a": null, "b": 0}]', '[{"a": [1], "b": 1}]',
                 '[{"a": 1, "b": {"x": 1}}]', '[{"a": 2.5, "b": 25}]', '[{"a": 0.0, "b": 0}]',
                 '[{"a": [1], "b": [1.0]}]', '[{"a": [1], "b": [2]}]', '[{"a": [1], "b": {}}]'):
        expected = _reference(template, _MSGS, False, json.loads(text))
        assert render(_MSGS, tools=text) == expected, text
    assert render(_MSGS, tools='[{"a": [1], "b": [1]}]') == "TrueFalse"
    _same(chat, "{{ tools[0].a == tools[0].b }}{{ tools[0].a == 'x' }}",
          [[{"a": 1, "b": 1}], [{"a": "x", "b": "y"}], [{"a": None, "b": None}]])
    # With an int or bool constant: Python's == of numbers (1.0 == 1,
    # True == 1, -0 == 0; a bool equal to a bool only by its value).
    _same(chat, "{% for x in tools %}{{ x == 2 }}{{ x != 7 }}{{ x == true }}{{ 2 == x }}"
          "{{ x == none }}{{ x == 0 }}{{ x == 1 }}{{ x == false }}{{ x == -2 }}|{% endfor %}",
          [[2, 3, -2, True, False, None, "2", [2], {"a": 2}, 20, 1.5, 2.5, 0, 1, 0.0, 1.0,
            -1, 10, 100, 0.5, 2.0, -2.0, 1.25]])
    # Spellings json.loads makes equal values of (2.0, 2.00, -0, -0.0, 0.000):
    # the C reads the text, not the parsed value.
    template = ("{% for x in tools %}{{ x == 2 }}{{ x == 1 }}{{ x == 0 }}{{ x == true }}"
                "{{ x == false }}{{ x == -20 }}{{ x == 20 }}|{% endfor %}")
    render = chat(template)
    for text in ("[2.0, 2.00, 2.5, -0, -0.0, 0.000, 1.0, 1.000, true, false, -20.0, -2]",
                 "[-0.10, 0.10, 10.0, 0.01, 20.00, 200, -200.0]"):
        expected = _reference(template, _MSGS, False, json.loads(text))
        assert render(_MSGS, tools=text) == expected, text
    # Python's str of an object, a list: Python's repr.
    _same(chat, "{{ tools[0] }}", [_TOOLS])
    _same(chat, "{{ tools[1].function.tags }}", [_TOOLS])


def test_tools_eq_float_constant(chat):  # noqa: F811  (the fixture)
    # == / != of a value of the tools and a float constant: Python's == of
    # numbers (2.0 == 2, True == 1.0, 0.5 == 0.50; an int beyond 2**53 by the
    # float's exact value: 2**60, not its repr's digits); a string, none, a
    # list, a dict never equal.
    template = ("{% for x in tools %}{{ x == 2.5 }}{{ x != 2.0 }}{{ 1.0 == x }}{{ x == -0.0 }}"
                "{{ x == 0.1 }}{{ x == 1e16 }}{{ x == 1.152921504606847e+18 }}{{ x == 1e-05 }}"
                "{{ x != 0.30000000000000004 }}|{% endfor %}")
    render = chat(template)
    for text in ('[2.5, 2.50, 2, 2.0, 1, true, false, 0, -0.0, 0.1, 0.10, 0.2, 0.0001, '
                 '10000000000000000, 10000000000000001, 1152921504606846976, '
                 '1152921504606847000, 0.3, "2.5", null, [2.5], {"a": 2.5}]',
                 # (negative ones; an int of 400 digits)
                 '[-2.5, -2, -0.1, -1152921504606846976, 1' + '0' * 399 + ']'):
        expected = _reference(template, _MSGS, False, json.loads(text))
        assert expected != -2
        assert render(_MSGS, tools=text) == expected, text
    _same(chat, "{% for x in tools %}{{ x == -2.5 }}{{ x != -1e+300 }}{% endfor %}",
          [[-2.5, 2.5, -2, "-2.5"]])
    # Against a list built at render time: not translated, refused before
    # that operand is translated (a string, an int: see
    # test_chat_eq_float_constant).
    with pytest.raises(UnsupportedError, match="float known only at the render"):
        chat("{% set l = [messages[0].content] %}{{ 2.5 == l }}")


def test_tools_in_float_constant(chat):  # noqa: F811  (the fixture)
    # in / not in with a float constant: of a list of constants (== of each,
    # see test_tools_eq_float_constant), in a value of the tools (Python's
    # in: an item equal by value; of an object its keys, strings: never; of
    # a string Python's error).
    template = ("{% for x in tools %}{{ x in [2.5, 1] }}{{ x not in [2.0, 'a'] }}"
                "{{ 2.5 in x if x is iterable and x is not string }}"
                "{{ 1.0 not in x if x is iterable and x is not string }}|{% endfor %}")
    render = chat(template)
    text = '[2.5, 1, 2, "a", true, null, [2.5, 1], [1.0], ["2.5"], {"a": 1}, {"2.5": 1}, []]'
    expected = _reference(template, _MSGS, False, json.loads(text))
    assert expected != -2
    assert render(_MSGS, tools=text) == expected
    template = "{% for x in tools %}{{ 2.5 in x }}{% endfor %}"  # (of a string: Python's error)
    assert _reference(template, _MSGS, False, ["a"]) == chat(template)(_MSGS, tools='["a"]') == -2
    # (of a list built at render time, undefined, a dict's keys / values, a
    # list of a bool)
    template = ("{% for x in tools %}{% set l = [x, 1] %}{{ 2.5 in l }}{{ 1.0 in [true] }}"
                "{{ 2.5 in x.zz }}|{% endfor %}{{ 2.5 in tools[1].keys() }}"
                "{{ 2.5 in tools[1].values() }}{{ 2.5 in (tools[2] | list) }}")
    tools = [2.5, {"a": 2.5}, [2.5]]
    expected = _reference(template, _MSGS, False, tools)
    assert expected != -2
    assert chat(template)(_MSGS, tools=json.dumps(tools)) == expected
    template = "{% set l = ['a', 'b'] %}{{ 2.5 in l }}{{ 2.5 not in l }}"  # (a list of strings)
    assert _reference(template, _MSGS, False, None) == chat(template)(_MSGS) == "FalseTrue"
    # Of a list of constants: of each == (a message's field too).
    template = "{% for m in messages %}{{ m.role in ['user', 2.5] }}{% endfor %}"
    expected = _reference(template, _MSGS, False, None)
    assert expected != -2
    assert chat(template)(_MSGS) == expected
    # In the messages, a message: never (see test_chat_in_messages).
    template = "{{ 2.5 in messages }}{{ 2.5 in messages[0] }}"
    assert _reference(template, _MSGS, False, None) == chat(template)(_MSGS) == "FalseFalse"


def test_tools_for_string(chat):  # noqa: F811  (the fixture)
    # A for over a string of the tools: its characters (decoded: escapes).
    _same(chat, "{% for t in tools %}{% for c in t.function.name %}{{ loop.index }}{{ c }}"
          "{% if c == '\u00e9' %}!{% endif %}{% if loop.last %}.{{ loop.length }}{% endif %}"
          "{% endfor %};{% endfor %}{% for c in tools[0].function.description %}[{{ c }}]"
          "{% endfor %}",
          [_TOOLS, [{"function": {"name": "\u00e9\U0001f642\"", "description": "a\nb"}}],
           [{"function": {"name": "", "description": ""}}]])
    # Its count is not bounded by an array's (65536): loop's ints checked
    # (beyond a 32-bit long: fails).
    render = chat("{% for c in tools[0].function.name %}{% if loop.last %}"
                  "{{ loop.index + 2147418111 }}{% endif %}{% endfor %}")
    assert render(_MSGS, tools=[{"function": {"name": "a" * 65536}}]) == "2147483647"
    assert render(_MSGS, tools=[{"function": {"name": "a" * 65537}}]) == -2


def test_tools_scratch(chat):  # noqa: F811  (the fixture)
    # A string with escapes and a tojson kept: in the rest of the text
    # buffer; too small: as cap too small.
    template = "{% for t in tools %}{% set d = t | tojson %}{{ d }}{{ t.function.description }}" \
               "{% endfor %}"
    render = chat(template)
    assert render(_MSGS, tools=_TOOLS) == _reference(template, _MSGS, False, _TOOLS)
    assert render(_MSGS, tools=_TOOLS, text_cap=64) == -1


def test_tools_set(chat):  # noqa: F811  (the fixture)
    # A set of a value of the tools: per iteration of a for (Jinja's
    # scope), in a branch not taken the outer value.
    tools = [{"a": "x\ny", "b": 2}, {"a": "z"}]
    _same(chat, "{% for m in messages %}{% if loop.first %}{% set x = tools[0].a %}{% endif %}"
          "{{ x }}|{% endfor %}", [tools], messages=[("user", "a"), ("user", "b")])
    _same(chat, "{% if messages | length > 5 %}{% set tools = tools[0] %}{% endif %}"
          "{{ tools | tojson }}{% set y = tools[1] %}{{ y.a }}", [tools])


def test_tools_not_translated(chat):  # noqa: F811  (the fixture)
    # A read of the tools the render does not translate: translated as if
    # none were passed, with tools the render's error.
    render = chat("{{ tools | map('string') | join(',') if tools else 'none' }}")
    assert render(_MSGS) == "none"
    assert render(_MSGS, tools=_TOOLS) == -2
    # (a generator joined: translated, see test_chat_generator_operand)
    template = "{{ tools | map(attribute='type') | join(',') if tools else 'none' }}"
    assert chat(template)(_MSGS, tools=_TOOLS) == _reference(template, _MSGS, False, _TOOLS)
