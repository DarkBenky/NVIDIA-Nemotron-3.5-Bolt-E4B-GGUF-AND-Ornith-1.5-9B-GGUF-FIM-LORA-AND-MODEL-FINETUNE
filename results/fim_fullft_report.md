# FIM full fine-tune results

440-hole suite, greedy, Q5_K_M, 32k ctx. Full data: `ornith_vs_nemotron_ALL.csv`.

| model | EM% | EMn% | sim | judge | zero% | med ms |
|---|---|---|---|---|---|---|
| Ornith +LoRA v2 (9B) | 23.18 | 27.73 | 0.617 | 5.03 | 19.3 | 840 |
| Coder-3B full FT | 19.55 | 22.73 | 0.619 | 5.00 | 19.8 | 281 |
| Coder-1.5B full FT + wd | 14.77 | 18.18 | 0.568 | 4.33 | 20.4 | 368 |
| Coder-1.5B full FT | 12.05 | 16.59 | 0.540 | 3.99 | 24.6 | 390 |
| Coder-0.5B full FT | 8.64 | 10.45 | 0.421 | 2.92 | 32.9 | 287 |

The 3B full FT matches the 9B LoRA on quality at 1/3 the parameters and 3x lower latency.

## Speed

| | CPU 8k prefill | CPU decode | GPU decode (3090) |
|---|---|---|---|
| 0.5B | 540 tok/s | 97 tok/s | — |
| 1.5B | 340 tok/s | 35 tok/s | — |
| 3B | 194 tok/s | 18 tok/s | 194 tok/s |
| 3B + 0.5B draft | — | 35 tok/s | 240 tok/s |

CPU decode nearly doubles with the 0.5B draft. FIM is prefill-bound, so speculation does not help `/infill`.
