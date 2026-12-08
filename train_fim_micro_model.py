import os
os.environ.setdefault("HF_HOME", "/media/user/2TB/huggingface_cache")
os.environ.setdefault("DIST_PATH", "distribution-coder05b.json")

from transformers import AutoModelForCausalLM
from train_lora_fim_common import train

# Coder-0.5B already fills FIM holes (24 layers / hidden 896 / tied embeddings), so it is a micro
# base that does not have to learn the FIM format from zero. lrPeak was 5e-5 and the warmup acted
# as a sweep: train loss bottomed at opt 20 (LR 2.1e-5) and rose monotonically to 5e-5, so the
# peak has to stay below ~2e-5. lrTail also ends the run at 50 + lrTail optimizer steps.
# 0.26 GiB at int4, so it fits the 3060 alongside the 3B: CUDA_VISIBLE_DEVICES=0 python this
if __name__ == "__main__":
    train({
        "base": "Qwen/Qwen2.5-Coder-0.5B",
        "autoClass": AutoModelForCausalLM,
        "fimTokens": ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
        "dropTowers": (),
        "fullFinetune": True,
        "saveBest": True,
        "realVal": True,
        "lrPeak": 1e-5,
        "lrTail": 4000,
        "minFreeGiB": 5,
        "wandbProject": "fim-small-fullft",
        "wandbName": "coder05b-fullft",
        "saveDir": "/media/user/2TB/fullft-coder05b",
    })
