# Ornith migration report — 2026-11-28

Everything below was executed unattended between 06:40 and 08:00 by the agent.
Machine was powered off afterwards; nothing was left half-applied.

## 1. Training (Ornith v2)

Warm start from the v1 adapter (`out/lora-ornith-v1`) onto the new
`openbmb/UltraData-Stack-v3-L2` dataset. Fresh wandb run `vzw8xzr6`.

| item | value |
|---|---|
| config | `RESUME_LORA=out/lora-ornith-v1 LR_PEAK=5e-5`, then `LR_TAIL=2800` after a restart at step 7056 |
| finished | raw step 55,056 (`LR tail finished`), LR reached 0 |
| adapter | `out/lora-ornith-v2-final` (889 MB fp32) |
| GGUF | `/media/user/2TB/ornith-fim-lora-v2.gguf` (445 MB, 256 tensors) |
| v1 preserved | `out/lora-ornith`, `out/lora-ornith-v1`, `out/lora-ornith-v2-r1`, `-r2` |

Train loss plateaued at ~0.46 and `val_acc` at ~76.9%. As in v1, the val curves
were flat and told us nothing about quality; only the benchmark did.

## 2. FIM benchmark (440 holes, same judge as every other arm)

| arm | quant / ctx | EM % | EMnorm % | sim_char | median ms | judge /10 | perfect % | zero % |
|---|---|---|---|---|---|---|---|---|
| Ornith base | Q5_K_M 32k | 0.91 | 5.91 | 0.3284 | 1530 | 2.475 | 7.50 | 34.32 |
| Ornith + LoRA v1 | Q5_K_M 32k | 15.68 | 19.55 | 0.5651 | 957 | 4.055 | 24.37 | 25.51 |
| **Ornith + LoRA v2** | **Q5_K_M 32k** | **23.18** | **27.73** | **0.6172** | **840** | **5.030** | **34.32** | **19.32** |
| Ornith + LoRA v2 | Q6_K 262k + MTP | 23.41 | 27.50 | 0.6184 | 816 | 4.895 | 33.41 | 20.00 |

Paired v2 vs v1 on identical holes: similarity **+0.0521**, 154 better / 84 worse
/ 202 tie, exact match **69 -> 102** of 440.

**Conclusion: the new dataset helped a lot.** Exact match +48% relative, judge
score +24%, and it is 12% faster.

Q6_K at full context is statistically identical to Q5_K_M at 32k (EM +0.23pp,
judge -0.14, similarity +0.0012). Higher quant bought nothing measurable.

## 3. Quant x KV fit matrix on the RTX 3060 at 262,144 ctx

`-ngl 99 -ub 512`, MTP on. VRAM is the process's measured footprint.

| quant | KV | loads | VRAM | prefill 3.7k / 18k | decode 3.7k / 18k |
|---|---|---|---|---|---|
| Q4_K_M | f16 | no (OOM) | — | — | — |
| Q4_K_M | q8_0 | no (OOM) | — | — | — |
| Q4_K_M | q4_0 | yes | 9.98 GiB | 1257 / 1225 t/s | 74.0 / 68.2 t/s |
| Q5_K_M | f16 | no (OOM) | — | — | — |
| Q5_K_M | q8_0 | no (OOM) | — | — | — |
| Q5_K_M | q4_0 | yes | 10.66 GiB | 1234 / 1206 t/s | 71.0 / 67.6 t/s |
| Q6_K | f16 | no (OOM) | — | — | — |
| Q6_K | q8_0 | no (OOM) | — | — | — |
| Q6_K | q4_0 | yes | 11.39 GiB | 1175 / 1149 t/s | 68.3 / 62.5 t/s |

**Only q4_0 KV reaches 262,144 on a 12 GB card.** q8_0 KV OOMs even with Q4_K_M,
so "full context" and "unquantised KV" are mutually exclusive here. The earlier
estimate that q8_0 would need 4.78 GiB was roughly 1.6x too optimistic.

## 4. Long-context recall

Codeword planted at the start of the document, thinking disabled, answer must be
the exact code.

- KV quant A/B, Q5_K_M at 64k ctx: q8_0 and q4_0 both recalled at 24k and 48k
  tokens, with identical answers -> no measurable q4_0 damage.
- Full context, Q4_K_M / Q5_K_M / Q6_K at 262,144, depths 24k and 106k tokens:
  **6/6 correct**. Prefill at 106k tokens is 668-695 t/s (~2.5 min).

## 5. What is deployed

Both small-model units now serve Ornith. Router logic is untouched.

| unit | device | role |
|---|---|---|
| `llama-server-zeta` | `--device CUDA1` (3090) | Strata unloaded |
| `llama-server-zeta-3060` | `--device CUDA0` (3060) | Strata loaded |

Common flags: `Q5_K_M` + `ornith-fim-lora-v2.gguf`, `--ctx-size 262144`,
`--batch-size 16384 --ubatch-size 512`, `--cache-type-k/v q4_0`,
`--flash-attn on`, `--jinja`, `--parallel 1`,
`--spec-type draft-mtp --spec-draft-n-max 2`, port 8030, alias `ornith-1.5-9b`.

Why Q5_K_M and not Q6_K: Q6_K measured no better at full context, and with the
real batch size it leaves under 0.3 GiB on the 3060. Q5_K_M measures 11.39 GiB
there, ~0.9 GiB of headroom.

`--batch-size 16384` is required, not cosmetic: llama.cpp caps the `/infill`
prefix at `3/4 * n_batch`, so 16384 allows ~12k-token prompts. The previous
Nemotron value of 65520 would also work but costs memory.

Rollback: both units have `.bak-ornith-20261128-073959` copies.

## 6. Verified after deploy

| check | result |
|---|---|
| router fast path (3090) | `/small/` chat and `/infill` OK |
| big-mode trigger | fast profile stopped, 3060 profile started, request overflowed to DeepSeek as designed |
| 3060 residency | Ornith at **11,389 MiB** |
| Strata coexistence | 3090 22,880 MiB + 3060 11,409 MiB simultaneously |
| `/infill` in big mode | correct completion from the 3060 |
| `/small/` chat in big mode | correct answer in 1.08 s |

## 7. Known limits

- MTP does not help `/infill` (prefill-bound); it is kept on because it is worth
  1.4-1.5x on chat and branching per endpoint would be more complex than it saves.
- q4_0 KV at 262k showed no recall loss on the needle test, but that is a coarse
  probe; long-range exact recall could still differ from q8_0 in subtler ways.
- `syntax_valid` is still blank in the comparison table: the tree-sitter grammars
  are missing on this machine, so `metrics.py` returns False for every row.
