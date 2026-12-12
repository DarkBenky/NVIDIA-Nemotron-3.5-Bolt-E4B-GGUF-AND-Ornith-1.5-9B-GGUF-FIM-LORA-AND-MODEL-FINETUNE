# Tasks to be done

- [x] Use this dataset instead of current: https://huggingface.co/datasets/openbmb/UltraData-Stack-v3-L2
- [ ] Test training small model for just FIM
- [ ] Add Int4 QAT to the full fine-tune (train_fim_small_model.py): torchao QATConfig prepare/convert already wired in train_lora_fim_common.py behind the `qat` profile flag; enable with `"qat": True`. Caveat to fix first: chunkLoss/validStep compute logits as h @ headW.T, bypassing the lm_head module, so the head would not be fake-quantized.

```python
import torch
import os
import bitsandbytes as bnb
from transformers import AutoModelForCausalLM, AutoTokenizer
from torchao.quantization import quantize_, Int4WeightOnlyConfig
from torchao.quantization.qat import QATConfig

# Create a dummy text file
with open("dummy.txt", "w") as f:
    f.write("This is a dummy text file for training. " * 5000)

# 1. Setup Model & Tokenizer
model_id = "Qwen/Qwen2.5-3B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="cuda"
)

# 2. Enable Gradient Checkpointing (Crucial for 3B full fine-tune on 24GB VRAM)
model.gradient_checkpointing_enable()

# 3. Prepare QAT (Fake Quantization)
base_config = Int4WeightOnlyConfig(group_size=128)
quantize_(model, QATConfig(base_config, step="prepare"))

# 4. 8-bit Optimizer
optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=1e-5)

# 5. Simple Data Loader
def get_sample(filepath, tokenizer, max_length=2048):
    with open(filepath, "r") as f:
        text = f.read()

    tokens = tokenizer(text, return_tensors="pt").input_ids[0]

    for i in range(0, len(tokens) - max_length, max_length):
        chunk = tokens[i:i + max_length].unsqueeze(0)  # Shape: (1, max_length)
        yield chunk, chunk.clone()  # input_ids, labels

# 6. Manual Training Loop
model.train()
steps = 5
sample_gen = get_sample("dummy.txt", tokenizer, max_length=2048)

for step in range(steps):
    try:
        input_ids, labels = next(sample_gen)
    except StopIteration:
        break

    input_ids = input_ids.to("cuda")
    labels = labels.to("cuda")

    optimizer.zero_grad()

    outputs = model(input_ids=input_ids, labels=labels)
    loss = outputs.loss

    loss.backward()
    optimizer.step()

    print(f"Step {step + 1}/{steps} | Loss: {loss.item():.4f}")

# 7. Convert to actual Int4
quantize_(model, QATConfig(base_config, step="convert"))
print("Converted to Int4 successfully.")
```

- [ ] prune model embedding based on distribution.json the tokes that are not used will be discarded
- [x] rerun 0.5B and 1.5B with the saveBest fix: it keyed on rv_em, which is 0.00% on all 65 holes, so "new best val -0.0000" fired once and *-best is a copy of the first eval, not the best. Now keys on rv_sim; 3B r4 is the first run with a trustworthy -best
    - [x] 0.5B r5: final EM 11.14 / judge 2.99, -best EM 11.82 / judge 3.00 (r4 was 9.77) => fix confirmed, -best > final like rv_sim said
    - [x] 1.5B r3: final EM 14.77 / judge 4.03, -best EM 15.00 / judge 4.16 vs r2 15.45 => within noise, rv_sim last-quarter means are 0.5921 (r2) vs 0.5898 (r3); both plateaued, so a third 1.5B run is not worth it
- [x] replace this problematic validation with real valuation we use to eval model because this one is problematic
    - [x] save this runs in diffrent wandb project
    - [x] do not use judge in validation to reduce cost
- [ ] after training store table of last hidden state => next correct token (qwen 2.5 coder 3B + 0.5B)
    - [ ] fill the table only where there is strong miss match between model next token prediction and the correct next token
    - [ ] run the test first in python inference engine (slower but just for test) build the FIM prompt same as loadValid() HEAD + prefix + [SUF] + suffix + [MID] + middle so hidden states match llama.cpp later
    - [ ] table from training data set, tune ratio on testcorpus, final numbers on pinned 440 holes (do not pick ratio on the 440 and report same 440)
    - [ ] sweep fixed ratios first no adapter, rank by sim/judge not em, if we see uplift then decide if adapter makes sense
    - [ ] if uplift then patch llama.cpp to expose last hidden state and mix there for comparable numbers with results/ornith_vs_nemotron_ALL.csv
    - [ ] adapter (if needed) should decide mix ratio from h, neighbor distance and model entropy, train it on held out data with model and table frozen, include all positions not just miss matches so it learns to abstain
    - [ ] try first fine tuned ration if we can see improvement we should add small block that will decide the ration of the model prediction and table value
