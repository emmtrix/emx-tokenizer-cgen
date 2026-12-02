# emx-tokenizer-cgen

Generates portable, static C code from a Hugging Face `tokenizer.json`, for
embedded targets without dynamic memory management
([requirements](AGENTS.md#c-code-requirements)).

The regular expressions of a tokenizer (pre-tokenizer splits, normalizer
replacements) are compiled to C by
[emx-regex-cgen](https://github.com/emmtrix/emx-regex-cgen); this project
handles everything else in `tokenizer.json`: pre-tokenizer and normalizer
pipelines, the vocabulary and the model (BPE, WordPiece, Unigram).

Status: encoding with BPE, byte-level (GPT-2 style) or over characters with
byte fallback (Llama-2 style), the NFC, `Replace` and `Prepend` normalizers,
`Split`, `Digits`, `Punctuation` and `ByteLevel` pre-tokenizers, added tokens and the
special tokens of the `TemplateProcessing`, `RobertaProcessing` and
`BertProcessing` post-processors.  [`tests/data/support_status.md`](tests/data/support_status.md)
tracks, per model of a pinned set of popular Hugging Face models, whether
the generated tokenizer encodes a text corpus to the same token ids as
`tokenizers`, and which pipeline components each model needs.

```python
import json
from emx_tokenizer_cgen import generate

with open("tokenizer.json", encoding="utf-8") as f:
    c_source = generate(json.load(f), prefix="tok")
# size_t tok_encode(const char *text, size_t len, uint32_t *ids, size_t cap);
```

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check src/ tests/
.venv/bin/python -m pytest
.venv/bin/python tools/fetch_tokenizers.py    # ~300 MB, pinned revisions
.venv/bin/python tools/support_status.py      # tests/data/support_status.md
```

How the report is built and checked: [AGENTS.md](AGENTS.md#test-first-support-status).

## License

MIT, see [LICENSE](LICENSE).
