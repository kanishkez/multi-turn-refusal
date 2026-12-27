"""Phase 46: the results sync skips *.safetensors, so each trained adapter is uploaded here as soon as its training report exists."""
import os, sys, time
from huggingface_hub import HfApi
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); O = f"{ROOT}/results/phase46"; left = sys.argv[1:] or ["fast", "think"]
while left:
    for w in list(left):
        if os.path.exists(f"{O}/train_{w}.json"):   # written after save_pretrained
            try:
                HfApi().upload_folder(repo_id=os.environ.get("QRR_HF_REPO", "kanishkez/multi-turn-refusal"), repo_type="dataset", folder_path=f"{O}/adapters/{w}", path_in_repo=f"results/phase46/adapters/{w}", commit_message=f"phase 46 adapter {w}")
                left.remove(w); print("UPLOADED", w, time.strftime("%T"), flush=True)
            except Exception as e:
                print("RETRY", w, repr(e)[:200], flush=True)
    time.sleep(20)
