import os
os.environ.setdefault("HF_HOME", "/media/user/2TB/huggingface_cache")

from transformers import AutoModelForCausalLM
from train_lora_fim_common import train

# Qwen2.5-3B ships the FIM tokens natively. Full fine-tune on the same data, sampler and
# validation set as the ornith LoRA runs, so adapter-vs-full-FT is comparable.
# Resume: RESUME_LORA=<checkpoint dir> + STEP_OFFSET
if __name__ == "__main__":
    train({
        "base": "Qwen/Qwen2.5-3B",
        "autoClass": AutoModelForCausalLM,
        "fimTokens": ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
        "dropTowers": (),
        "fullFinetune": True,
        "minFreeGiB": 18,
        "wandbProject": "fim-small-fullft",
        "saveDir": "/media/user/2TB/fullft-qwen25-3b",
    })
