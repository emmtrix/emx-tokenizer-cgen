"""tools/support_status.py's table of the models."""

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "support_status", Path(__file__).parent.parent / "tools" / "support_status.py")
assert _SPEC is not None and _SPEC.loader is not None
support_status = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(support_status)


def test_model_table_results_first():
    # The results (supported, chat template, round trip, regexes) right of
    # the model, before its components: seen without scrolling.
    sections = {"normalizer": ["NFC"], "pre_tokenizer": ["ByteLevel"],
                "post_processor": [], "decoder": ["ByteLevel"]}
    row = ("org/m", "BPE", sections, 1, 2, 18, "bos; 1", "–", "✅ 7 of 7", "✅")
    assert support_status.model_table([row], 19) == [
        "| Model | Supported | Chat template | Round trip | Regexes | Type | Normalizer "
        "| Pre-tokenizer | Post-processor | Decoder | Special tokens | Clean-up |",
        "|---|---|---|---:|---:|---|---|---|---|---|---|---|",
        "| org/m | ✅ | ✅ 7 of 7 | 18 of 19 | 1 of 2 | BPE | NFC | ByteLevel | – "
        "| ByteLevel | bos; 1 | – |",
    ]
