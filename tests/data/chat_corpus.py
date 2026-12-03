"""Conversations every model's chat template renders
(``tools/record_oracle.py`` records the prompt text of transformers'
``apply_chat_template``).  Each is a dict: ``messages`` (as transformers
takes them), ``add_generation_prompt`` and, for tool use, ``tools`` (JSON
schemas).  ``strftime_now`` is fixed to ``DATE``."""

from __future__ import annotations

from datetime import datetime

DATE = datetime(2026, 1, 2, 12, 0, 0)

_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "The city's name."},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}

CHATS: list[dict] = [
    {   # the minimal prompt
        "messages": [{"role": "user", "content": "Hello!"}],
        "add_generation_prompt": True,
    },
    {   # system prompt, several turns, ends with the model's answer
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "2 + 2 = 4."},
            {"role": "user", "content": "And times 3?"},
            {"role": "assistant", "content": "12."},
        ],
        "add_generation_prompt": False,
    },
    {   # the same history, asking for the next answer
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "2 + 2 = 4."},
            {"role": "user", "content": "And times 3?"},
        ],
        "add_generation_prompt": True,
    },
    {   # tool use: schema, call (arguments as a dict), result
        "messages": [
            {"role": "user", "content": "How warm is it in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "abc123XYZ", "type": "function",
                "function": {"name": "get_weather",
                             "arguments": {"city": "Paris", "unit": "celsius"}},
            }]},
            {"role": "tool", "tool_call_id": "abc123XYZ", "name": "get_weather",
             "content": "{\"temperature\": 21}"},
        ],
        "tools": [_WEATHER],
        "add_generation_prompt": True,
    },
    {   # reasoning before the answer (both field names in use)
        "messages": [
            {"role": "user", "content": "Is 17 prime?"},
            {"role": "assistant", "content": "Yes, 17 is prime.",
             "reasoning_content": "17 has no divisor between 2 and 4.",
             "thinking": "17 has no divisor between 2 and 4."},
            {"role": "user", "content": "And 21?"},
        ],
        "add_generation_prompt": True,
    },
    {   # reasoning in the last answer (templates drop it from older turns)
        "messages": [
            {"role": "user", "content": "Is 21 prime?"},
            {"role": "assistant", "content": "No, 21 = 3 * 7.",
             "reasoning_content": "21 is divisible by 3.",
             "thinking": "21 is divisible by 3."},
        ],
        "add_generation_prompt": False,
    },
    {   # non-ASCII text, a line break, characters a template might escape
        "messages": [
            {"role": "user", "content": "Grüße aus Köln! 你好 🙂\n\"<tag>\" & {braces}"},
        ],
        "add_generation_prompt": True,
    },
]
