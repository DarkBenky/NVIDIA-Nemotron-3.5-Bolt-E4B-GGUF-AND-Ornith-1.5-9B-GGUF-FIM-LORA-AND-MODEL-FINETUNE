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
- [ ] replace this problematic validation with real valuation we use to eval model because this one is problematic
    - [ ] save this runs in diffrent wandb project
    - [ ] do not use judge in validation to reduce cost
- [ ] after training store table of last hidden state => next correct token
    - [ ] try first fine tuned ration if we can see improvement we should add small block that will decide the ration of the model prediction and table value
