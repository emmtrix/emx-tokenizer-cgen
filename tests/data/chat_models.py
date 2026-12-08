"""Hugging Face models checked for their chat template only (no
``tokenizer.json``; see ``tools/fetch_tokenizers.py``): one per distinct
template the generator translates among the 400 most downloaded
text-generation models (2026-12-08), other than the templates of
``models.py``; each pinned to a commit of its repository.  All are public
and not gated: none needs a token."""

from __future__ import annotations

CHAT_MODELS: dict[str, str] = {
    "0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF": "ab8d7bd81d03117501e4da60cccdff4c80f0eea0",  # noqa: E501
    "abenzerps/Spark-X2.5-4B-GGUF": "5eb255d86a3d0a3db3c589d171f833ef4ff4b00a",
    "AEON-7/Gemma-4-12B-it-AEON-Abliterated-K4-BF16": "c0bb2501b4df6bfe0a3eda8a68ed2fbe541a258c",
    "AEON-7/Gemma-4-26B-A4B-it-Uncensored-NVFP4": "c7e78e0c008527ee9bcda2ef3e0f52cde20b149e",
    "AEON-7/Gemma-4-31B-it-DECKARD-HERETIC-Uncensored-NVFP4": "68c692037af335f9d0e86e12c6867ccbd9353f3c",  # noqa: E501
    "AEON-7/Gemma-4-E4B-DECKARD-HERETIC-NVFP4": "5e71408c2b0a33079fc853049c190cabb4273b19",
    "AEON-7/Gemma-4-E4B-it-Uncensored-NVFP4": "0ad59cb8510e3177beca48cb17c9d189e8bbd891",
    "AEON-7/supergemma4-26b-abliterated-multimodal-nvfp4": "5b89b15d265a4aaef6bc2f9e474ff0601d3e342b",  # noqa: E501
    "bloomer010/Ling-3.0-tiny-GGUF": "1689ed175d244e05a9fb251f193f57b3e887c6e3",
    "cyankiwi/MiniCPM-SALA-AWQ-8bit": "6fe18f158e17be2dec656cd7afd586487dc0433c",
    "deepseek-ai/DeepSeek-R1": "56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "6e8885a6ff5c1dc5201574c8fd700323f23c25fa",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B": "711ad2ea6aa40cfca18895e8aca02ab92df1a746",
    "dphn/dolphin-2.9.1-yi-1.5-34b": "0141cba238d0faad09bc240ea7af14c9ea5aec44",
    "farbodtavakkoli/OTel-2.0-Decision-26B-A4B-4bit": "7ff608e3d02a1960dac5a3da518fc80878a972d4",
    "farbodtavakkoli/OTel-2.0-LLM-31B-IT": "dd9a4c46b67a6483dd6e8886db6c54cf5279e211",
    "farbodtavakkoli/OTel-LLM-32B-IT": "4a5de6a0d9754185a8d672bd6dfabb0ed0747256",
    "h2oai/h2o-danube3-500m-chat": "c202f976c26875541e738ea978c8158fa536da9a",
    "hugging-quants/gemma-2-9b-it-AWQ-INT4": "6e62725da8e92309167814dad7aacc0ed8cb2484",
    "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "ibm-granite/granite-4.1-30b-fp8": "aa99937ea2b8acf605601a0789ad2daea26b4c7e",
    "katuni4ka/tiny-random-deepseek-v3": "9e56bebd7c1fda4920e0ed9ae9f090e13d02c363",
    "katuni4ka/tiny-random-phi3": "585361abfee667f3c63f8b2dc4ad58405c4e34e2",
    "kindlingai/glm-5.3-exlr8-k2-k3-k4": "dd57fcf4d123831b0996c97d0702f0033ecf76fd",
    "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct": "553ea250b9a5317231459279d5847d6cf955b9aa",
    "llamafactory/tiny-random-Llama-3": "bf2a2e3bf199ad2ee96f02a3c00246c608db22a8",
    "lmstudio-community/KAT-Dev-MLX-8bit": "3a8502f0d8e94df236a6f80a089bdb5120fa48e2",
    "microsoft/Phi-4-mini-instruct": "cfbefacb99257ffa30c83adab238a50856ac3083",
    "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit": "019cc73c45c770444708a6dd8690c66243cc5c80",
    "moonshotai/Kimi-K2-Instruct": "fd1984e2b7a3350dbf7305fe73a4ede25c14de50",
    "NousResearch/Hermes-3-Llama-3.1-8B": "896ea440e5a9e6070e3d8a2774daf2b481ab425b",
    "nvidia/Gemma-4-26B-A4B-NVFP4": "a19cfe00be84568a6867111c9a68c9c44fdcffe6",
    "nvidia/Nemotron-Labs-Diffusion-8B": "16c67f0560b912e93e0cabb6e0c4f5c3086d95fc",
    "nvidia/Nemotron-Mini-4B-Instruct": "791833e92ebddb0bc2c1007f6d2b6764f886a2ae",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4": "6efb4a2a1c1fa277ce7b3df7a1416255011b1c99",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16": "2dc98e2afe4face0e4ce40972a915c45368bd34a",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "77df655d5e9f8362164ed14dd8b48f8bce657498",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4": "bee7596271d1495f6992ae224aefde4410e816b8",  # noqa: E501
    "nvidia/Qwen2.5-VL-7B-Instruct-NVFP4": "d13bb1f2d8fbbd9f16cbb7688c8d6b6932d797d7",
    "nvidia/Qwen3.6-35B-A3B-NVFP4": "1355db6a052410cfd62085d94b58866fd0f2c3c5",
    "OBLITERATUS/Qwen3.8-27B-OBLITERATED": "a58c3b53b3ce71551eafde2ed5ec8df48e0f4ff8",
    "openbmb/MiniCPM5-1B": "ac83f813ba7da263c51a9f3ec37c2072597e54af",
    "openbmb/MiniCPM5-2B": "42433e90dad95123ab87729fd7011e7110629556",
    "openbmb/MiniCPM5-2B-MLX": "c8c072dbfbc5ce9c8faf3fbff9665b86fdc29c62",
    "ornith-ai/Ornith-1.0-35B": "5df2ed3f675c7beaa490328cc70bb573b65fb660",
    "ornith-ai/Ornith-1.0-397B-FP8": "8b61f97a8512d9d01bff1a9625c9a16730e115bb",
    "ornith-ai/Ornith-1.0-9B": "83dc1f5e24ef8527af019a6b3bf66ac0f1c2c999",
    "ornith-ai/Ornith-1.5-9B-NVFP4": "155f200d85ad58464571c77d5e1122ea5d419d7b",
    "peculiar-ragdoll/Sharp-Spark-X2.5-4B-GGUF": "7ffdc99a8aeb8575362b7f5e4fc6c4637d4f1661",
    "PhillyLabs/KAT-Coder-V2.5-Dev-35B-A3B-ABLITERATED-UNCENSORED-PHILADELPHIA-CLASS": "cc16ae5f78e364eaf4665651ff46a3a36cf33de4",  # noqa: E501
    "Qwen/Qwen2-7B": "453ed1575b739b5b03ce3758b23befdb0967f40e",
    "Qwen/Qwen2-7B-Instruct": "f2826a00ceef68f0f2b946d945ecc0477ce4450c",
    "Qwen/Qwen2.5-0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "Qwen/Qwen2.5-Math-1.5B-Instruct": "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35",
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "Qwen/Qwen3-4B-Thinking-2507": "768f209d9ea81521153ed38c47d515654e938aea",
    "Qwen/Qwen3-8B-Base": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": "b2cff646eb4bb1d68355c01b18ae02e7cf42d120",
    "Qwen/Qwen3-Coder-Next-FP8": "da6e2ed27304dd39abadd9c82ef50e8de67bdd4c",
    "rapid-mlx/Ling-3.0-tiny-MLX-4bit": "9ff45b05f51c42631b70f8d2f8e0d9fd4470edfe",
    "Salesforce/Llama-xLAM-2-8b-fc-r": "a0efe39a575ef33d1d233cb2e799ae053b636c0e",
    "stepfun-ai/Step-3.5-Flash": "ab446a3de5e171ea341227e24bb1f090e1b771f7",
    "tencent/Hy3-preview": "549c2b3a0fd5b9a6c6059a9935bf0d59ab69d75a",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
    "trl-internal-testing/tiny-Qwen3ForCausalLM": "92ee0a3c801d3ffbec16626c3b9f5fe60e778253",
    "webAI-Official/TwIL-LM3": "8ae76904e5d23c09b5eb23bf13370fa950355eb5",
    "YuYu1015/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated-NVFP4": "af962b8fc79a02d68f9c96a7bb70df0c3395159b",  # noqa: E501
    "zai-org/GLM-4.7-Flash": "7dd20894a642a0aa287e9827cb1a1f7f91386b67",
    "zai-org/GLM-5": "c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2",
    "zai-org/GLM-5.2": "cf457fa734ab149ffef225f80893eb38c6ff5cdc",
    "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
}
