import os
os.environ.setdefault("HF_HOME", "/media/user/2TB/huggingface_cache")
os.environ.setdefault("DIST_PATH", "distribution-coder3b.json")

from transformers import AutoModelForCausalLM
from train_lora_fim_common import train

# Coder-3B already knows FIM (the plain 3B never used the tokens in FIM positions), so the only
# thing this run changes against the Ornith LoRA runs is adapter-vs-full-FT. lrPeak/lrTail pin
# the full-FT schedule: env.py's 1e-4 is the LoRA value and wrecked the first attempt.
# lrTail also ends the run: lrScale() breaks at 50 + lrTail = 2050 optimizer steps.
if __name__ == "__main__":
    train({
        "base": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "autoClass": AutoModelForCausalLM,
        "fimTokens": ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
        "dropTowers": (),
        "fullFinetune": True,
        "saveBest": True,
        "realVal": True,
        "lrPeak": 2e-5,
        "lrTail": 2000,
        "minFreeGiB": 18,
        "wandbProject": "fim-small-fullft",
        "wandbName": "coder3b-fullft",
        "saveDir": "/media/user/2TB/fullft-coder3b",
    })
