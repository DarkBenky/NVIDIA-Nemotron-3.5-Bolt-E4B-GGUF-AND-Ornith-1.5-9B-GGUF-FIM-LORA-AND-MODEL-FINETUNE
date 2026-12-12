import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json, math, random, sys, torch
from collections import Counter
from datasets import interleave_datasets, load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from pyarrow.dataset import ParquetFragmentScanOptions
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer
from env import (HF_TOKEN, ACCUM as ACCUM_DEFAULT, CLIP as CLIP_DEFAULT,
                 LORA_ALPHA as LORA_ALPHA_DEFAULT, LORA_R as LORA_R_DEFAULT,
                 LR_PEAK as LR_PEAK_DEFAULT, LR_TAIL as LR_TAIL_DEFAULT,
                 OPT_8BIT as OPT_8BIT_DEFAULT, SAVE_EVERY as SAVE_EVERY_DEFAULT)
import wandb as wb

FIM_LEN = 4096
MAXLEN = FIM_LEN
# token budgets, not char budgets: chars per token swings ~2x between files
FIM_NEED = MAXLEN - 5
FIM_MIN = 256
# real /infill fills a median of 2 tokens, but FIM training standard (SantaCoder/BigCode) splits
# documents with uniformly random cut points, giving ~1200-token spans. Mix both: short inserts
# for autocomplete, random spans so suffix attention is actually exercised
FIM_HOLE_SHORT = 0.50    # short bucket: 1-16 tokens
FIM_HOLE_MED = 0.25      # medium bucket: 17-256 tokens; the rest is a standard random span
# `lo` below always leaves a >=64-token suffix, so short suffixes were never trained on. Captures
# say "\n\n" is 75.4% of requests (1 token); the vscode client appends "\n" unconditionally so it
# cannot send an empty one, but the router serves /infill openly and a direct caller can, which
# would leave [SUF] adjacent to [MID] - so that transition gets a small share anyway
FIM_SUFFIX_SHORT = 0.28
ACCUM = int(os.environ.get("ACCUM", ACCUM_DEFAULT))
SHUFFLE = 2000
# a full-FT checkpoint is ~6.4 GB, so the interval comes from env.py (SAVE_EVERY=... still overrides)
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", SAVE_EVERY_DEFAULT))
VALID_DIR = "/home/user/Desktop/fimTester/testcorpus"
VAL_SAMPLES = 160
VAL_SHORT_SAMPLES = 48
# must be a multiple of ACCUM: the check runs inside the `(step+1) % ACCUM == 0` block
VAL_EVERY = int(os.environ.get("VAL_EVERY", ACCUM * 63))
# real validation reuses the benchmark's pinned holes; generation costs seconds, so eval less often
VAL_BENCH_PATH = "/media/user/2TB/fullft_440_resolved.json"
VAL_BENCH_SAMPLES = int(os.environ.get("VAL_BENCH_SAMPLES", 64))
VAL_WANDB_PROJECT = os.environ.get("VAL_WANDB_PROJECT", "fim-fullft-realval")
EXT = (".c", ".h", ".go", ".py", ".vue", ".sql", ".js", ".ts", ".html", ".cpp", ".rs")
# UltraData-Stack-v3-L2 is stack-v3-train filtered to ~20% of files and has one split per
# language, so only the splits whose files can pass EXT are worth streaming. The weights are
# how much of each language we actually write, not the corpus shares (go is 1.65% there)
DATASET = "openbmb/UltraData-Stack-v3-L2"
SPLITS = (("python", 0.225), ("javascript", 0.225), ("cpp", 0.225), ("go", 0.225), ("rust", 0.10))

LR_PEAK = float(os.environ.get("LR_PEAK", LR_PEAK_DEFAULT))
LR_TAIL = int(os.environ.get("LR_TAIL", LR_TAIL_DEFAULT))
CLIP = float(os.environ.get("CLIP", CLIP_DEFAULT))
LORA_R = int(os.environ.get("LORA_R", LORA_R_DEFAULT))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", LORA_ALPHA_DEFAULT))
OPT_8BIT = int(os.environ.get("OPT_8BIT", OPT_8BIT_DEFAULT))

tok = model = backbone = headW = cap = peft = None
params, opt, sched = [], None, None
PRE_ID = SUF_ID = MID_ID = None
HEAD_IDS = []
TRAINABLE_PARAMS = TRAINABLE_BYTES = 0
DIST_PATH = os.environ.get("DIST_PATH", "distribution.json")
DIST_TMP = f"distribution.{os.getpid()}.tmp"   # two runs in the same cwd must not share a temp file
tokenCounts = Counter()

def dumpTokenDistribution():
    # cumulative over the whole run; JSON object keys are strings, so ids come back as str.
    # temp + rename so a kill mid-write cannot leave a truncated file
    with open(DIST_TMP, "w") as f:
        json.dump({"total": sum(tokenCounts.values()), "counts": dict(tokenCounts)}, f)
    os.replace(DIST_TMP, DIST_PATH)

def loadBase(profile):
    # .cuda() picks cuda:0, which without CUDA_DEVICE_ORDER is the fastest card (the 3090), not
    # nvidia-smi's PCI-ordered device 0. Fail before a long download instead of on a mid-load OOM
    freeGiB = torch.cuda.mem_get_info()[0] / 2 ** 30
    if freeGiB < profile["minFreeGiB"]:
        raise SystemExit(f"{torch.cuda.get_device_name(0)}: need ~{profile['minFreeGiB']}G free, "
                         f"have {freeGiB:.1f}G - stop llama-server-zeta and the router first")
    t = AutoTokenizer.from_pretrained(profile["base"], token=HF_TOKEN)
    m = profile["autoClass"].from_pretrained(profile["base"], dtype=torch.bfloat16, token=HF_TOKEN).cuda()
    try:
        x = t("def fibonacci(n):", return_tensors="pt").to("cuda")
        print(t.decode(m.generate(**x, max_new_tokens=60, do_sample=False)[0]))
    except Exception as e:
        print(f"generation check skipped: {type(e).__name__}: {str(e)[:120]}")
    # text-only: skip the vision/audio towers the checkpoint also carries
    for name in profile["dropTowers"]:
        if hasattr(m.model, name):
            delattr(m.model, name)
    return t, m

def setup(profile):
    global tok, model, backbone, headW, cap, peft, params, opt, sched, PRE_ID, SUF_ID, MID_ID, HEAD_IDS
    global TRAINABLE_PARAMS, TRAINABLE_BYTES, LR_PEAK, LR_TAIL
    # a profile may pin its own schedule: a full fine-tune needs ~10x smaller LR than a LoRA,
    # and inheriting the LoRA value silently wrecks the run. Explicit env vars still win, since
    # a resume needs a tail shortened by the steps already spent.
    LR_PEAK = float(os.environ.get("LR_PEAK", profile.get("lrPeak", LR_PEAK)))
    LR_TAIL = int(os.environ.get("LR_TAIL", profile.get("lrTail", LR_TAIL)))
    tok, model = loadBase(profile)
    model.config.get_text_config().use_cache = False

    backbone = getattr(model.model, "language_model", model.model)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # multimodal wrappers return None from get_output_embeddings, but both carry a real lm_head
    head = model.get_output_embeddings()
    headW = (head if head is not None else model.lm_head).weight
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)

    PRE_ID, SUF_ID, MID_ID = (tok.convert_tokens_to_ids(x) for x in profile["fimTokens"])
    # a tokenizer swap would otherwise train a whole run against unk or a duplicate id
    assert len({PRE_ID, SUF_ID, MID_ID}) == 3, f"FIM tokens are not distinct: {(PRE_ID, SUF_ID, MID_ID)}"
    for tid, name in zip((PRE_ID, SUF_ID, MID_ID), profile["fimTokens"]):
        assert tok.decode([tid]) == name, f"{name} -> id {tid} decodes to {tok.decode([tid])!r}"
    # Qwen3.5 has no BOS token, Gemma4 does, so the label mask length follows the tokenizer
    HEAD_IDS = [i for i in (tok.bos_token_id, PRE_ID) if i is not None]

    if profile.get("fullFinetune"):
        # no adapter: peft is just an alias so the rest of the file needs no branches
        if os.environ.get("RESUME_LORA"):
            m = profile["autoClass"].from_pretrained(os.environ["RESUME_LORA"],
                                                     dtype=torch.bfloat16, token=HF_TOKEN).cuda()
            model.load_state_dict(m.state_dict(), strict=False)
            del m
        if profile.get("qat"):
            from torchao.quantization import Int4WeightOnlyConfig, quantize_
            from torchao.quantization.qat import QATConfig
            quantize_(model, QATConfig(Int4WeightOnlyConfig(group_size=128), step="prepare"))
        peft = model
    else:
        # llama.cpp only supports LoRA on linear layers, so no embeddings or lm_head
        cfg = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=r".*\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
        )
        peft = (PeftModel.from_pretrained(model, os.environ["RESUME_LORA"], is_trainable=True)
                if os.environ.get("RESUME_LORA") else get_peft_model(model, cfg))
    if hasattr(peft, "print_trainable_parameters"):
        peft.print_trainable_parameters()
    peft.train()  # GradientCheckpointingLayer only checkpoints when self.training, and from_pretrained returns eval mode

    # embed_tokens is 1.89 GiB, frozen by PEFT, and read once per step as a table lookup, so parking
    # it on the second card costs one seq x 4096 bf16 copy of its output instead of the ~1 s/step that
    # moving 0.40 GiB layers over the x1 link would cost (their compute comes along, this has none)
    if profile.get("offloadEmbed") and torch.cuda.device_count() > 1:
        emb, compDev = backbone.embed_tokens, headW.device
        emb.to("cuda:1")
        emb.register_forward_pre_hook(lambda m, a: (a[0].to(m.weight.device),) + tuple(a[1:]))
        # checkpointing saves this tensor as layer 0's input, so the recompute re-reads it in place
        emb.register_forward_hook(lambda m, a, out: out.to(compDev))

    params = [p for p in peft.parameters() if p.requires_grad]
    # the adapter is exactly these tensors, so numel*itemsize is the size llama.cpp will load
    TRAINABLE_PARAMS = sum(p.numel() for p in params)
    TRAINABLE_BYTES = sum(p.numel() * p.element_size() for p in params)
    # the two FP32 Adam moments are 1.74 GiB for this adapter; 8-bit cuts them to 0.43 GiB
    weightDecay = float(os.environ.get("WEIGHT_DECAY", profile.get("weightDecay", 0.0)))
    if OPT_8BIT:
        import bitsandbytes as bnb
        opt = bnb.optim.Adam8bit(params, lr=LR_PEAK, weight_decay=weightDecay)
    else:
        opt = torch.optim.AdamW(params, lr=LR_PEAK, weight_decay=weightDecay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lrScale)

def lrScale(s):
    if s < 50:
        return (s + 1) / 50
    if LR_TAIL <= 0:
        return 1.0
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - 50) / LR_TAIL)))

# the fp32 logits are chunk x vocab x 4 bytes: 512 tokens needs 485 MiB for the chunk alone and
# 1.0 GiB peak, 128 tokens needs 121 MiB and 0.28 GiB. Measured 0.30 s either way, so chunk small
def chunkLoss(h, w, labels, chunk=128):
    # starts as a graph-connected zero so an all-masked sample still has a grad path
    total, count, correct, exact = h.sum() * 0, 0, 0, True
    def f(hh, yy):
        logits = (hh @ w.T).float()
        if cap:
            logits = torch.tanh(logits / cap) * cap
        loss = torch.nn.functional.cross_entropy(logits, yy, ignore_index=-100, reduction="sum")
        hit = (logits.argmax(-1) == yy) & (yy != -100)
        return loss, hit.sum(), (hit | (yy == -100)).all()
    for i in range(0, h.size(0), chunk):
        y = labels[i:i + chunk]
        n = (y != -100).sum().item()
        if n == 0:
            continue
        loss, hits, em = checkpoint(f, h[i:i + chunk], y, use_reentrant=False)
        total = total + loss
        correct += int(hits)
        exact = exact and bool(em)
        count += n
    return total / max(count, 1), correct, count, exact

def loadValid():
    samples = []
    for lang in sorted(os.listdir(VALID_DIR)):
        d = os.path.join(VALID_DIR, lang)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            lines = open(os.path.join(d, name), errors="ignore").read().split("\n")
            for start, span in ((len(lines) // 4, 1), (len(lines) // 4, 3), (len(lines) // 2, 1),
                                (len(lines) // 2, 3), (3 * len(lines) // 4, 1), (3 * len(lines) // 4, 3)):
                md = tok("\n".join(lines[start:start + span]), add_special_tokens=False)["input_ids"]
                pf = tok("\n".join(lines[:start]), add_special_tokens=False)["input_ids"]
                sf = tok("\n".join(lines[start + span:]), add_special_tokens=False)["input_ids"]
                if not md or len(pf) < 8 or len(sf) < 4:
                    continue
                ids = HEAD_IDS + pf + [SUF_ID] + sf + [MID_ID] + md + [tok.eos_token_id]
                labels = [-100] * (len(HEAD_IDS) + 2 + len(pf) + len(sf)) + md + [tok.eos_token_id]
                samples.append((ids, labels, len(HEAD_IDS) + len(pf) + 1, len(sf)))
    random.Random(0).shuffle(samples)
    valid = [(ids, labels) for ids, labels, _, _ in samples[:VAL_SAMPLES]]
    validShort = []
    for index, (ids, labels, suffixStart, suffixLen) in enumerate(samples[:min(VAL_SHORT_SAMPLES, VAL_SAMPLES)]):
        keepEnd = suffixStart + index % 4
        suffixEnd = suffixStart + suffixLen
        validShort.append((ids[:keepEnd] + ids[suffixEnd:], labels[:keepEnd] + labels[suffixEnd:]))
    return valid, validShort

@torch.no_grad()
def validStep(valid):
    wasTraining = backbone.training
    backbone.eval()
    loss, count, hit, exact, eosP = 0.0, 0, 0, 0, 0.0
    for ids, labels in valid:
        h = backbone(input_ids=torch.tensor([ids]).cuda()).last_hidden_state[0]
        y = torch.tensor(labels[1:] + [-100]).cuda()
        ok = True
        for i in range(0, h.size(0), 512):
            yi = y[i:i + 512]
            if not (yi != -100).any():
                continue
            logits = (h[i:i + 512] @ headW.T).float()
            if cap:
                logits = torch.tanh(logits / cap) * cap
            loss += float(torch.nn.functional.cross_entropy(logits, yi, ignore_index=-100, reduction="sum"))
            pred = logits.argmax(-1)
            hit += int(((pred == yi) & (yi != -100)).sum())
            count += int((yi != -100).sum())
            ok = ok and bool(((pred == yi) | (yi == -100)).all())
            j = h.size(0) - 2   # -2 breaks when the last chunk is size 1, so index the absolute position instead
            if i <= j < i + logits.size(0):
                eosP += float(torch.softmax(logits[j - i], -1)[tok.eos_token_id])
        exact += int(ok)
    backbone.train(wasTraining)
    n = max(len(valid), 1)
    return {"val_loss": loss / max(count, 1), "val_acc": 100 * hit / max(count, 1),
            "val_em": 100 * exact / n, "val_eos_p": eosP / n}

def loadBenchHoles():
    # same pinned holes the 440-case benchmark uses, so val numbers are comparable to the CSV.
    # the file is ordered by language, so take a proportional sample instead of the first N
    sys.path.insert(0, "/home/user/Desktop/fimTester/suite")
    from runner import rebuild_holes
    holes = rebuild_holes(json.load(open(VAL_BENCH_PATH)))
    byLang = {}
    for h in holes:
        byLang.setdefault(h.language, []).append(h)
    out = []
    for lang, group in byLang.items():
        n = max(1, round(VAL_BENCH_SAMPLES * len(group) / len(holes)))
        out.extend(random.Random(0).sample(group, min(n, len(group))))
    return out

@torch.no_grad()
def benchValidStep(holes):
    # greedy generation through the real FIM prompt format; no judge call, only free metrics
    from metrics import exact_match, normalize, postprocess, similarity
    from spans import trim_context
    wasTraining = backbone.training
    backbone.eval()
    # generate() builds its own KV cache; the training graph holds most of the 3060 already
    torch.cuda.empty_cache()
    em = sim = simt = 0.0
    for hole in holes:
        # the benchmark caps context at max_context_size - max_tokens; do the same or a 700k-char
        # hole will OOM the 3060 during generate()
        prefix, suffix, _ = trim_context(hole.prefix, hole.suffix, 32768 - 128)
        pf = tok(prefix, add_special_tokens=False)["input_ids"]
        sf = tok(suffix, add_special_tokens=False)["input_ids"]
        ids = [PRE_ID] + pf + [SUF_ID] + sf + [MID_ID]
        out = model.generate(input_ids=torch.tensor([ids]).cuda(), max_new_tokens=64,
                             do_sample=False, pad_token_id=tok.eos_token_id)
        raw = tok.decode(out[0][len(ids):].tolist())
        norm = postprocess(raw, hole.language, hole.indent)
        gold = normalize(hole.removed_text)
        em += exact_match(norm, gold)
        c, t = similarity(norm, gold)
        sim += c
        simt += t
    backbone.train(wasTraining)
    torch.cuda.empty_cache()
    n = max(len(holes), 1)
    return {"rv_em": 100 * em / n, "rv_sim": sim / n, "rv_simt": simt / n}

def codeStream(seed):
    # this dataset has one row per file (not per repo) and one split per language, so the
    # languages have to be interleaved by hand; within a language files still arrive repo by
    # repo, so shuffle within a buffer to break up similar runs
    names, probs = zip(*SPLITS)
    scanOptions = ParquetFragmentScanOptions(pre_buffer=False, use_buffered_stream=True)
    ds = interleave_datasets([
        load_dataset(DATASET, split=name, streaming=True, token=HF_TOKEN,
                     batch_size=128, columns=["relative_path", "content"],
                     fragment_scan_options=scanOptions)
        for name in names
    ], probabilities=probs, seed=seed)
    rng = random.Random(seed)
    buf = []
    for f in ds:
        code = f["content"]
        if not (code and f["relative_path"].endswith(EXT) and len(code) < 60000):
            continue
        ids = tok(code, add_special_tokens=False)["input_ids"]
        if len(ids) < FIM_MIN:
            continue
        # whole file: capping at 2*FIM_NEED hid everything past token 8182, so the tail of
        # every large file was never sampled. makeFim() picks the window across all of it
        buf.append(ids)
        if len(buf) >= SHUFFLE:
            yield buf.pop(rng.randrange(len(buf)))
    rng.shuffle(buf)
    yield from buf

def makeFim(ids):
    wlen = min(len(ids), int(2 ** random.uniform(math.log2(FIM_MIN), math.log2(FIM_NEED))))
    start = random.randint(0, len(ids) - wlen)
    w = ids[start:start + wlen]
    u = random.random()
    if u < FIM_HOLE_SHORT:
        hole = min(16, int(2 ** random.uniform(0, math.log2(17))))
    elif u < FIM_HOLE_SHORT + FIM_HOLE_MED:
        hole = min(256, max(17, int(2 ** random.uniform(math.log2(17), math.log2(257)))))
    else:
        a, b = sorted(random.sample(range(wlen), 2))
        hole = b - a
    lo = min(64, wlen // 4)
    hole = min(hole, wlen - 2 * lo)
    # production mostly sends a 1-token suffix ("\n\n"), so set the suffix length directly on
    # part of the samples instead of letting `lo` floor it at 64 tokens on every one. 0 appears
    # 1 in 7 here (~4% overall) only so a direct /infill caller that sends "" is still covered
    tail = (random.choice((0, 1, 1, 1, 2, 2, 3)) if random.random() < FIM_SUFFIX_SHORT
            else random.randint(lo, wlen - hole - lo))
    cut = wlen - hole - tail
    pf, mid, sf = w[:cut], w[cut:cut + hole], w[cut + hole:]
    out = HEAD_IDS + pf + [SUF_ID] + sf + [MID_ID] + mid + [tok.eos_token_id]
    labels = [-100] * (len(HEAD_IDS) + 2 + len(pf) + len(sf)) + mid + [tok.eos_token_id]
    return out, labels, hole

def trainStep(ids, labels):
    tokenCounts.update(ids)  # every token the model sees, including FIM markers and eos
    ids = torch.tensor([ids]).cuda()
    labels = torch.tensor(labels[1:] + [-100]).cuda()
    h = backbone(input_ids=ids).last_hidden_state[0]
    loss, correct, tokens, exact = chunkLoss(h, headW, labels)
    (loss / ACCUM).backward()
    return loss.item(), correct, tokens, exact

def train(profile):
    # before setup() so the LoRA init is reproducible too; the sample stream is otherwise
    # unseedable and two runs of the same config cannot be compared
    seed = int(os.environ.get("SEED", 0))
    random.seed(seed)
    torch.manual_seed(seed)
    setup(profile)
    runId = os.environ.get("WANDB_RUN_ID")
    stepBase = int(os.environ.get("STEP_OFFSET", 0))
    wb.init(project=profile["wandbProject"], id=runId, resume="allow" if runId else None,
            name=profile.get("wandbName"),
            config={"trainable_params": TRAINABLE_PARAMS, "adapter_mib": round(TRAINABLE_BYTES / 2 ** 20, 1),
                    "base": profile["base"],
                    "dataset": DATASET, "dataset_splits": dict(SPLITS), "dataset_ext": list(EXT),
                    "seed": seed, "lr_peak": LR_PEAK, "lr_tail": LR_TAIL, "accum": ACCUM,
                    "fim_len": FIM_LEN, "fim_suffix_short": FIM_SUFFIX_SHORT, "shuffle": SHUFFLE,
                    "resume_lora": os.environ.get("RESUME_LORA")})
    saveDir = os.environ.get("SAVE_DIR", profile["saveDir"])
    # saveDir is overwritten on every SAVE_EVERY, so the best-val weights are lost: keep a second
    # copy that is only written when val_loss improves. ~6.4 GB for a 3B, 1 GB for a 0.5B
    bestVal, lastVal = float("inf"), None
    # QAT fake-quant weights must be converted to real Int4 before they are written out;
    # save_pretrained on a prepared-but-unconverted model would store the fake-quant tensors
    def save():
        nonlocal bestVal
        if profile.get("qat"):
            from torchao.quantization import Int4WeightOnlyConfig, quantize_
            from torchao.quantization.qat import QATConfig
            quantize_(model, QATConfig(Int4WeightOnlyConfig(group_size=128), step="convert"))
        peft.save_pretrained(saveDir)
        if profile.get("saveBest") and lastVal is not None and lastVal < bestVal:
            bestVal = lastVal
            peft.save_pretrained(saveDir + "-best")
            print(f"  new best val {bestVal:.4f} -> {saveDir}-best")
        if profile.get("qat"):
            quantize_(model, QATConfig(Int4WeightOnlyConfig(group_size=128), step="prepare"))
    realVal = profile.get("realVal", False)
    rvWb = None
    if realVal:
        # separate project so these curves do not mix with the old val_loss runs
        rvWb = wb.init(project=VAL_WANDB_PROJECT, name=profile.get("wandbName"),
                       config={"base": profile["base"], "lr_peak": LR_PEAK, "lr_tail": LR_TAIL,
                               "val_samples": VAL_BENCH_SAMPLES, "seed": seed}, reinit=True)
        benchHoles = loadBenchHoles()
        print(f"real validation: {len(benchHoles)} benchmark holes -> {VAL_WANDB_PROJECT}")
    print("Starting training...")
    valid, validShort = (None, None) if realVal else loadValid()
    if not realVal:
        print(f"validation set: {len(valid)} held-out holes, {len(validShort)} short-suffix variants")
    lossSum, correctSum, tokenSum, emSum = 0.0, 0, 0, 0
    holeBuf = []
    for step, doc in enumerate(codeStream(seed)):
        ids, labels, hole = makeFim(doc)
        holeBuf.append(hole)
        loss, correct, nTok, exact = trainStep(ids, labels)
        lossSum += loss
        correctSum += correct
        tokenSum += nTok
        emSum += int(exact)
        if (step + 1) % ACCUM == 0:
            gradNorm = torch.nn.utils.clip_grad_norm_(params, CLIP)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            acc = 100 * correctSum / max(tokenSum, 1)
            print(f"Step {stepBase + step + 1}, Loss {lossSum / ACCUM:.4f}, Acc {acc:.2f}%")
            hs = sorted(holeBuf)
            wb.log({"loss": lossSum / ACCUM, "loss_last": loss, "lr": sched.get_last_lr()[0],
                    "grad_norm": gradNorm.item(), "seq_len": len(ids),
                    "token_acc": acc, "exact_match": 100 * emSum / ACCUM,
                    "hole_mean": sum(hs) / len(hs),
                    "hole_med": hs[len(hs) // 2],
                    "hole_p90": hs[int(len(hs) * 0.9)],
                    "hole_le4_pct": 100 * sum(1 for h in hs if h <= 4) / len(hs),
                    "hole_ge64_pct": 100 * sum(1 for h in hs if h >= 64) / len(hs)}, step=stepBase + step + 1)
            # every optimizer step so a kill loses at most ACCUM samples of distribution data
            dumpTokenDistribution()
            if (step + 1) % VAL_EVERY == 0:
                if realVal:
                    v = benchValidStep(benchHoles)
                    # rv_em is 0.00% on all 65 holes for small models, so it never distinguishes
                    # evals; rv_sim is the usable signal. lower is better for saveBest.
                    lastVal = -v["rv_sim"]
                    rvWb.log(v, step=stepBase + step + 1)
                    print(f"  real val em {v['rv_em']:.2f}%, sim {v['rv_sim']:.4f}")
                else:
                    v = validStep(valid)
                    lastVal = v["val_loss"]
                    if validShort:
                        v.update({f"val_short_{key.removeprefix('val_')}": value
                                  for key, value in validStep(validShort).items()})
                        print(f"  short-suffix val loss {v['val_short_loss']:.4f}, em {v['val_short_em']:.1f}%")
                    wb.log(v, step=stepBase + step + 1)
                    print(f"  val loss {v['val_loss']:.4f}, acc {v['val_acc']:.2f}%, em {v['val_em']:.1f}%, p_eos {v['val_eos_p']:.3f}")
            if LR_TAIL > 0 and sched.last_epoch >= 50 + LR_TAIL:
                save()
                print(f"LR tail finished at step {stepBase + step + 1}, stopping")
                break
            lossSum, correctSum, tokenSum, emSum = 0.0, 0, 0, 0
            holeBuf = []
        if step % SAVE_EVERY == SAVE_EVERY - 1:
            save()

    if rvWb is not None:
        rvWb.finish()
    print("Training finished.")
