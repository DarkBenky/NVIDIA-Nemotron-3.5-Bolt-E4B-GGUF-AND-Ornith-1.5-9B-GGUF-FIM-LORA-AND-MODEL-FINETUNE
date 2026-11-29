# Publishing the FIM Adapter to Hugging Face

## Overview

This document plans the publication of the FIM adapter (Nemotron-3.5-Bolt-E4B
with FIM capability) to the Hugging Face Hub. The adapter consists of:

1. **Base model**: `NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF` (Q5_K_M or BF16)
2. **LoRA adapter**: `ornith-fim-lora-v2.gguf` (FIM-specific fine-tuning)

## HF Token

The Hugging Face token is stored in `env.py` (git-ignored, never commit it):

```python
HF_TOKEN="hf_..."
```

## Required Files for Upload

### 1. README.md (Model Card)

The model card is the most important file. It should include:

- **Title and description** of the FIM adapter
- **Model architecture** details
- **Training methodology** (FIM-specific)
- **Usage instructions** (llama.cpp, llama-server)
- **License information**
- **Citation format**

### 2. config.json

Model configuration file describing the model architecture. For GGUF models,
this typically includes:

```json
{
  "model_type": "llama",
  "hidden_size": 4096,
  "intermediate_size": 14336,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "vocab_size": 151936,
  "max_position_embeddings": 65536,
  "torch_dtype": "float16"
}
```

### 3. tokenizer.json

The tokenizer file (converted from the original HF tokenizer).

### 4. GGUF Files

- **Base model**: `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf`
- **LoRA adapter**: `ornith-fim-lora-v2.gguf`

### 5. LICENSE

License file (typically Apache-2.0 or MIT).

## Publishing Workflow

### Step 1: Create HF Repository

Use the Hugging Face CLI or the `huggingface_hub` library:

```bash
# Using huggingface_hub
python -m huggingface_hub.cli login
huggingface-cli create-model --repo-id nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-FIM

# Or via web UI: https://huggingface.co/new
```

### Step 2: Prepare Files

Organize files in the repository structure:

```
nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-FIM/
├── README.md
├── config.json
├── tokenizer.json
├── LICENSE
├── model.gguf          # Base model
└── adapter.gguf        # LoRA adapter
```

### Step 3: Upload Files

```bash
# Upload base model
huggingface-cli upload-model nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-FIM \
  --file model.gguf --config config.json --tokenizer tokenizer.json

# Upload LoRA adapter
huggingface-cli upload-model nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-FIM \
  --file adapter.gguf
```

### Step 4: Verify

Check the repository on the HF Hub and ensure all files are accessible.

## Notes

- The HF token in `env.py` should be used for authentication
- Ensure the model card includes proper attribution to NVIDIA
- Test the FIM functionality after publishing
- Consider adding example prompts for FIM usage

## TODO Items

- [ ] Create README.md model card
- [ ] Create config.json
- [ ] Convert tokenizer to HF format
- [ ] Add LICENSE file
- [ ] Upload base model GGUF
- [ ] Upload LoRA adapter GGUF
- [ ] Verify FIM functionality
- [ ] Test llama.cpp integration
