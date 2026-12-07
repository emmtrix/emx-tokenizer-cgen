"""The Hugging Face models whose ``tokenizer.json`` the generator is checked
against, each pinned to a commit of its repository
(``tools/fetch_tokenizers.py`` downloads them).  All are public: none needs a
token."""

from __future__ import annotations

MODELS: dict[str, str] = {
    "openai-community/gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "EleutherAI/gpt-neox-20b": "c292233c833e336628618a88a648727eb3dff0a7",
    "FacebookAI/roberta-base": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
    "microsoft/phi-2": "810d367871c1d460086d9f82db8696f2e0a0fcd0",
    "microsoft/phi-4": "2db69c1c3e91a05d2c64a3185acfbaf36f744e25",
    "microsoft/Phi-3-mini-4k-instruct": "f39ac1d28e925b323eae81227eaba4464caced4e",
    "unsloth/Llama-3.2-1B-Instruct": "5a8abab4a5d6f164389b1079fb721cfab8d7126c",
    "unsloth/Meta-Llama-3.1-8B-Instruct": "a2856192dd7c25b842431f39c179a6c2c2f627d1",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "mistralai/Mistral-7B-v0.1": "27d67f1b5f57dc0953326b2601d68371d40ea8da",
    "mistralai/Mistral-Small-24B-Instruct-2501": "8f4e4ef338fcc155464a42e15580e27a3bc91dd9",
    "unsloth/Mistral-Nemo-Instruct-2407": "e9976040f42d8a5590ed58cefe973061b3f973b5",
    "deepseek-ai/DeepSeek-V3": "e815299b0bcbac849fa540c768ef21845365c9eb",
    "deepseek-ai/deepseek-coder-6.7b-base": "ce2207a8bfef3ee92bd7dd4cc31c52cfa0046912",
    "deepseek-ai/deepseek-llm-7b-base": "7683fea62db869066ddaff6a41d032262c490d4f",
    "unsloth/gemma-2-2b": "25319945f7fd83b8b903e12081777b7eef2ba993",
    "unsloth/gemma-3-1b-it": "5b11413a10db4e486ef16a20101fd028f8f2499c",
    "google/gemma-4-E2B-it": "4adf15748de9e1a0097b6274cee9c15836c41c37",
    "tiiuae/falcon-7b": "ec89142b67d748a1865ea4451372db8313ada0d8",
    "tiiuae/Falcon3-7B-Instruct": "1e57a0ecd176c7c139f289c60a74e57f887c3dfb",
    "bigscience/bloom": "7f10a99ce7c08f03c7719a586cb2cbda1433ac05",
    "bigcode/starcoder2-7b": "bb9afde76d7945da5745592525db122d4d729eb1",
    "allenai/OLMo-2-1124-7B": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
    "HuggingFaceTB/SmolLM2-1.7B": "effd688a12921b4cc83e3312b6feb579f70f9c71",
    "ibm-granite/granite-3.1-8b-instruct": "4009206d5fc95d2e65a7b7633e159d6e97e25d35",
    "openai/gpt-oss-20b": "6cee5e81ee83917806bbde320786a8fb61efebee",
    "Xenova/gpt-4o": "7956d98f2a83b2751a98ea7136fdf7fe6cf54e69",
    "Xenova/gpt-4": "1d9f1f1b1fae88c0e4df1dab0a397f8de6229075",
    "zai-org/GLM-4.5": "cbb2c7cfb52fa128a9660cb1a7a78e017899e115",
    "THUDM/glm-4-9b-chat-hf": "8599336fc6c125203efb2360bfaf4c80eef1d1bf",
    "stabilityai/stablelm-2-1_6b": "f499ead74c53749bd93cebc6ce8bc0d7bdf1eaef",
    "MiniMaxAI/MiniMax-M1-80k": "8d1494b1a260e22040d5b9b2eb332eb44500b34d",
    "Salesforce/codegen-350M-mono": "d9107f71cca463240db1143f4a75a927a27fcb27",
    "google-t5/t5-base": "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
    "google-bert/bert-base-uncased": "86b5e0934494bd15c9632b12f734a8a67f723594",
}
