import os
os.environ.setdefault("HF_HOME", "/media/user/2TB/huggingface_cache")
os.environ.setdefault("DIST_PATH", "distribution-coder15b.json")

from transformers import AutoModelForCausalLM
from train_lora_fim_common import train

# Coder-1.5B fills FIM holes (28 layers / hidden 1536 / tied embeddings), so like the 0.5B and 3B
# it only needs to be refined, not taught the format. The Instruct variant is measurably better at
# infilling here: 40 held-out holes, greedy, 48 tokens -> sim 0.4618 vs 0.3864 for the base
# (the 0.5B goes the other way, 0.2832 vs 0.3665, so that one stays on the base model).
# lrPeak/lrTail follow the 3B recipe; lrScale() stops the run by itself at 50 + lrTail steps.
# Measured 10.99 GiB peak, so it fits the 11.66 GiB 3060 with ~0.7 GiB to spare (the 3090 has the
# serving models on it). If it OOMs it is fragmentation, not size: lower SAVE_EVERY to lose less.
if __name__ == "__main__":
    train({
        "base": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "autoClass": AutoModelForCausalLM,
        "fimTokens": ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
        "dropTowers": (),
        "fullFinetune": True,
        "saveBest": True,
        "realVal": True,
        "lrPeak": 2e-5,
        "lrTail": 1500,
        "minFreeGiB": 11,
        "wandbProject": "fim-small-fullft",
        "wandbName": "coder15b-fullft",
        "saveDir": "/media/user/2TB/fullft-coder15b",
    })
