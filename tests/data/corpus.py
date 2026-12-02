"""The texts every model encodes for the support check.

One text per feature, so a failing text names what is missing: plain
English, contractions, code with tabs and CRLF, digits, accents and
non-Latin scripts, CJK, emoji, characters outside the BMP, Unicode white
space, the special tokens of common models written as plain text, and the
edge cases of empty and white-space-only input.
"""

from __future__ import annotations

NBSP, IDEO_SPACE, ZWSP, NEL = chr(0xA0), chr(0x3000), chr(0x200B), chr(0x85)
LS, PS, THIN, NNBSP = chr(0x2028), chr(0x2029), chr(0x2009), chr(0x202F)
# Three spellings of "A with ring" (precomposed, Angstrom sign, A + combining
# ring): unequal until a normalizer (NFC, NFKC, ...) unifies them.
A_RING = f"{chr(0xC5)} {chr(0x212B)} A{chr(0x30A)}"

TEXTS: list[str] = [
    "",
    " ",
    "Hello world!",
    "Hello world! It's 2026-12-01, we'll test THIS: don't, I'M, you'RE, they'Ve.",
    "    def foo(x):\r\n        return x**2  # comment\n\n\tTabs\tand   spaces   \n",
    "3.14159 1234567 0x1F 1,000,000 +49 (0)721",
    f"Ünïcödé façade naïve Straße ΑΒΓ αβγ Привет мир! ﬁ ﬀ {A_RING}",
    "日本語のテキスト、カタカナ。中文测试，标点！한국어 텍스트",
    "עברית العربية ١٢٣ हिन्दी पाठ। ภาษาไทย",
    "emoji 🙂🚀 👍🏽 👨‍👩‍👧 ¿Qué? «quotes» — dash…",
    "𝐀𝐁𝐂 bold 𝟙𝟚𝟛 𐐀𐐨 Deseret 𠀀𠀁 ext-B ✓ ≠ ∑ €100 £5 ½ ² Ⅻ",
    "CamelCaseWord HTTPServer iPhone xmlHTTPRequest URL/path/to/file.c ++i; a->b; x != y",
    f"nbsp{NBSP}here  {NBSP}{NBSP}two ideo{IDEO_SPACE}space ls{LS}ps{PS}nel{NEL}"
    f"thin{THIN}x {NNBSP} zw{ZWSP}sp",
    "   leading and trailing   ",
    "\n\n\nnew\n\nlines\n",
    "<|endoftext|> <s> </s> [CLS] [SEP] [MASK] <unk> <|im_start|>user<|im_end|>",
    "a" * 300,
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor "
    "incididunt ut labore et dolore magna aliqua.",
    # Detokenized spacing, what transformers' clean_up_tokenization_spaces
    # rewrites: " ." " ?" " !" " ," " ' " " n't" " 'm" " 's" " 've" " 're".
    "I 'm sure it 's fine , is n't it ? They 've said we 're done . Wow ! a ' b",
]
