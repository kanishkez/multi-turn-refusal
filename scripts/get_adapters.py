"""Downloads the trained adapters and puts them where the experiment scripts look for them.   python scripts/get_adapters.py"""
import json, os, shutil
from huggingface_hub import hf_hub_download
ROOT = os.environ.get("QRR_ROOT", "/marimo/work")
QWEN = os.environ.get("QRR_QWEN_LORA", "kanishkez/Qwen3.5-9B-refusal-lora"); LLAMA = os.environ.get("QRR_LLAMA_LORA", "kanishkez/Llama-3.1-8B-refusal-lora")
FILES = [(QWEN, "", "results/phase46/adapters/think2"), (LLAMA, "bal/", "results/phase53/adapters/bal"), (LLAMA, "qthink/", "results/phase53/adapters/qthink")]
for repo, sub, out in FILES:
    d = f"{ROOT}/{out}"; os.makedirs(d, exist_ok=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        if not os.path.exists(f"{d}/{f}"):
            shutil.copy(hf_hub_download(repo, sub + f), f"{d}/{f}")
    if repo == QWEN:   # published at the tested 40% strength; the scripts scale it themselves from full strength
        c = json.load(open(f"{d}/adapter_config.json")); c["lora_alpha"] = 32; json.dump(c, open(f"{d}/adapter_config.json", "w"), indent=1)
    print("adapter", out)
