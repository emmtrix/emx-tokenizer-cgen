# emx-tokenizer-cgen

Generates portable, static C code from a Hugging Face `tokenizer.json`.

The regular expressions of a tokenizer (pre-tokenizer splits, normalizer
replacements) are compiled to C by
[emx-regex-cgen](https://github.com/emmtrix/emx-regex-cgen); this project
handles everything else in `tokenizer.json`: pre-tokenizer and normalizer
pipelines, the vocabulary and the model (BPE, WordPiece, Unigram).

Status: project skeleton, no generator yet.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check src/ tests/
.venv/bin/python -m pytest
```

## License

MIT, see [LICENSE](LICENSE).
