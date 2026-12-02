#!/usr/bin/env python
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import math
import random
import time
from collections import deque

import numpy as np
import torch

from losses import policy_loss, token_logps
from reward import last_boxed, math_reward

PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("--model", default="Qwen/Qwen3.5-0.8B")
    a("--run-name", default=None)
    a("--steps", type=int, default=200)
    a("--prompts-per-step", type=int, default=16)
    a("--group-size", type=int, default=16)
    a("--max-new-tokens", type=int, default=2048)
    a("--max-model-len", type=int, default=3072)
    a("--levels", default="1,2,3,4")
    a("--temperature", type=float, default=1.0)
    a("--top-p", type=float, default=0.95)
    a("--top-k", type=int, default=64)
    a("--no-mask-replay", action="store_true")
    a("--lr", type=float, default=1e-6)
    a("--weight-decay", type=float, default=0.0)
    a("--grad-clip", type=float, default=1.0)
    a("--clip-low", type=float, default=0.2)
    a("--clip-high", type=float, default=0.28)
    a("--is-mode", choices=["mis", "tis", "none"], default="mis")
    a("--is-low", type=float, default=0.5)
    a("--is-high", type=float, default=2.0)
    a("--tis-cap", type=float, default=2.0)
    a("--sc", action="store_true")
    a("--adv-std", action="store_true")
    a("--minibatches", type=int, default=1)
    a("--lag", type=int, default=0)
    a("--gpu-mem", type=float, default=0.35)
    a("--kv-cache-gb", type=float, default=None)
    a("--tokens-per-microbatch", type=int, default=8192)
    a("--logit-chunk", type=int, default=128)
    a("--freeze-embed", action="store_true")
    a("--sleep", action="store_true")
    a("--enforce-eager", action="store_true")
    a("--eval-every", type=int, default=25)
    a("--eval-n", type=int, default=200)
    a("--eval-samples", type=int, default=4)
    a("--save", action="store_true")
    a("--seed", type=int, default=0)
    return p.parse_args(argv)


def load_math(tok, max_prompt_len, levels=(3, 4, 5)):
    from datasets import load_dataset

    def encode(problem):
        msgs = [{"role": "user", "content": problem + PROMPT_SUFFIX}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return list(tok(text, add_special_tokens=False)["input_ids"])

    keep = {f"Level {lv}": lv for lv in levels}
    train = []
    for x in load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train"):
        ans = last_boxed(x["solution"])
        if x["level"] in keep and ans:
            train.append(dict(problem=x["problem"], answer=ans, level=keep[x["level"]]))
    test = [dict(problem=x["problem"], answer=x["answer"]) for x in load_dataset("HuggingFaceH4/MATH-500", split="test")]
    for x in train + test:
        x["prompt_ids"] = encode(x["problem"])
    return ([x for x in train if len(x["prompt_ids"]) <= max_prompt_len],
            [x for x in test if len(x["prompt_ids"]) <= max_prompt_len])


def prompt_batches(train, k):
    while True:
        perm = np.random.permutation(len(train))
        for i in range(0, len(perm) - k + 1, k):
            yield [train[j] for j in perm[i:i + k]]


def load_trainer(args, device):
    import transformers
    model, errors = None, []
    for name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        try:
            model = getattr(transformers, name).from_pretrained(args.model, dtype=torch.bfloat16)
            break
        except Exception as e:
            errors.append(f"{name}: {e}")
    if model is None:
        raise RuntimeError("could not load the trainer model:\n" + "\n".join(errors))
    model.to(device)
    model.config.use_cache = False
    enable_ckpt = getattr(model, "activation_checkpointing_enable", None)
    if enable_ckpt is not None:
        enable_ckpt(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    for n, p in model.named_parameters():
        frozen = any(k in n for k in ("visual", "vision_tower", "mtp"))
        frozen |= args.freeze_embed and ("embed_tokens" in n or "lm_head" in n)
        p.requires_grad_(not frozen)
    return model


def checkpoint_keys(model_id):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    path = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"])
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return set(json.load(f)["weight_map"])
    keys = set()
    for name in os.listdir(path):
        if name.endswith(".safetensors"):
            with safe_open(os.path.join(path, name), "pt") as f:
                keys |= set(f.keys())
    return keys


def trainable_with_ckpt_names(model, keys):
    out, missing = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        tail = n.removeprefix("model.").removeprefix("language_model.")
        for cand in (n, "model.language_model." + tail, "model." + tail):
            if cand in keys:
                out.append((cand, p))
                break
        else:
            missing.append(n)
    if missing:
        raise RuntimeError(f"{len(missing)} trainable params have no checkpoint name, e.g. {missing[:5]}")
    return out


class CPUAdamW:

    def __init__(self, params, lr, weight_decay):
        self.params = params
        self.master = [p.detach().to("cpu", torch.float32) for p in params]
        for m in self.master:
            m.grad = torch.zeros_like(m)
        self.opt = torch.optim.AdamW(self.master, lr=lr, betas=(0.9, 0.999), eps=1e-8,
                                     weight_decay=weight_decay, foreach=True)

    @torch.no_grad()
    def step(self, max_norm):
        sq = [p.grad.float().pow(2).sum() for p in self.params if p.grad is not None]
        norm = torch.stack(sq).sum().sqrt().item() if sq else 0.0
        coef = min(1.0, max_norm / (norm + 1e-6)) if max_norm > 0 else 1.0
        for p, m in zip(self.params, self.master):
            if p.grad is None:
                m.grad.zero_()
                continue
            m.grad.copy_(p.grad)
            m.grad.mul_(coef)
            p.grad = None
        self.opt.step()
        for p, m in zip(self.params, self.master):
            p.copy_(m)
        return norm


def push_weights(llm, named):
    weights = [(n, p.detach()) for n, p in named]

    def _load(worker, ws):
        runner = worker.model_runner
        model = runner.model if hasattr(runner, "model") else runner.get_model()
        model.load_weights(weights=iter(ws))

    llm.collective_rpc(_load, args=(weights,))
    llm.reset_prefix_cache()


def parse_outputs(items, outs, args, mask_replay, version):
    K = max(args.top_k, 1)
    groups = []
    for x, out in zip(items, outs):
        group = []
        for o in out.outputs:
            ids = list(o.token_ids)
            lps = o.logprobs
            r = dict(prompt_ids=x["prompt_ids"], ids=ids, text=o.text, version=version,
                     truncated=o.finish_reason == "length", reward=math_reward(o.text, x["answer"]),
                     behav=np.array([lps[j][t].logprob for j, t in enumerate(ids)], dtype=np.float32))
            if mask_replay:
                n = len(ids)
                sup = np.zeros((n, K), dtype=np.int64)
                valid = np.zeros((n, K), dtype=bool)
                tgt = np.zeros(n, dtype=np.int64)
                q = np.zeros((n, K), dtype=np.float32) if args.sc else None
                for j, s in enumerate(o.sampling_mask.token_ids):
                    s = [int(t) for t in s]
                    m = len(s)
                    assert m <= K, f"support of size {m} exceeds top-k {K}"
                    sup[j, :m], sup[j, m:], valid[j, :m] = s, ids[j], True
                    tgt[j] = s.index(ids[j])
                    if args.sc:
                        d = lps[j]
                        qq = np.array([math.exp(d[t].logprob) if t in d else 0.0 for t in s])
                        q[j, :m] = qq / qq.sum()
                r.update(support=sup, valid=valid, target_idx=tgt, q=q)
            group.append(r)
        groups.append(group)
    return groups


def assign_advantages(groups, use_std):
    kept, dropped = [], 0
    for g in groups:
        rw = np.array([r["reward"] for r in g])
        if rw.std() == 0:
            dropped += 1
            continue
        adv = rw - rw.mean()
        if use_std:
            adv = adv / (rw.std() + 1e-6)
        for r, a in zip(g, adv):
            r["adv"] = float(a)
        kept.extend(g)
    return kept, dropped


def microbatches(rollouts, budget):
    out, cur, cur_max = [], [], 0
    for r in sorted(rollouts, key=lambda r: len(r["prompt_ids"]) + len(r["ids"]), reverse=True):
        L = len(r["prompt_ids"]) + len(r["ids"])
        if cur and max(cur_max, L) * (len(cur) + 1) > budget:
            out.append(cur)
            cur, cur_max = [], 0
        cur.append(r)
        cur_max = max(cur_max, L)
    if cur:
        out.append(cur)
    return out


def forward_tokens(model, W, mb, args, mask_replay, pad_id, device):
    B = len(mb)
    L = max(len(r["prompt_ids"]) + len(r["ids"]) for r in mb)
    inp = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    bi, ti = [], []
    for i, r in enumerate(mb):
        seq = r["prompt_ids"] + r["ids"]
        inp[i, :len(seq)] = torch.tensor(seq)
        att[i, :len(seq)] = 1
        p, n = len(r["prompt_ids"]), len(r["ids"])
        bi += [i] * n
        ti += range(p - 1, p - 1 + n)
    h = model.model(input_ids=inp.to(device), attention_mask=att.to(device), use_cache=False).last_hidden_state
    H = h[torch.tensor(bi, device=device), torch.tensor(ti, device=device)]
    targets = torch.tensor([t for r in mb for t in r["ids"]], device=device)
    kw = {}
    if mask_replay:
        K = max(int(r["valid"].sum(1).max()) for r in mb)

        def cat(key, dtype):
            return torch.from_numpy(np.concatenate([r[key][:, :K] for r in mb])).to(device=device, dtype=dtype)

        kw = dict(support=cat("support", torch.long), valid=cat("valid", torch.bool),
                  target_idx=torch.from_numpy(np.concatenate([r["target_idx"] for r in mb])).to(device),
                  q=cat("q", torch.float32) if args.sc else None, use_sc=args.sc)
    return token_logps(H, W, targets, args.temperature, args.logit_chunk, **kw)


def train_step(model, W, opt, rollouts, args, mask_replay, pad_id, device):
    random.shuffle(rollouts)
    parts = [rollouts[i::args.minibatches] for i in range(args.minibatches)]
    if args.minibatches > 1:
        with torch.no_grad():
            for mb in microbatches(rollouts, args.tokens_per_microbatch):
                lp = forward_tokens(model, W, mb, args, mask_replay, pad_id, device)[0].float().cpu().numpy()
                o = 0
                for r in mb:
                    r["prox"] = lp[o:o + len(r["ids"])]
                    o += len(r["ids"])
    sums, n_total, norms = {}, 0, []
    for part in parts:
        n_tok = sum(len(r["ids"]) for r in part)
        for mb in microbatches(part, args.tokens_per_microbatch):
            logp, sc = forward_tokens(model, W, mb, args, mask_replay, pad_id, device)
            behav = torch.from_numpy(np.concatenate([r["behav"] for r in mb])).to(device)
            adv = torch.tensor([r["adv"] for r in mb for _ in r["ids"]], device=device)
            if args.minibatches > 1:
                prox = torch.from_numpy(np.concatenate([r["prox"] for r in mb])).to(device)
            else:
                prox = logp.detach()
            loss, st = policy_loss(logp, prox, behav, adv, args, sc)
            (loss.sum() / n_tok).backward()
            for k, v in st.items():
                sums[k] = sums.get(k, 0.0) + v.sum().item()
            n_total += logp.numel()
        norms.append(opt.step(args.grad_clip))
    out = {k: v / n_total for k, v in sums.items()}
    out.update(tokens=n_total, grad_norm=float(np.mean(norms)))
    return out


def evaluate(llm, test, args, sp):
    items = test[:args.eval_n]
    outs = llm.generate([{"prompt_token_ids": x["prompt_ids"]} for x in items], sp, use_tqdm=False)
    s = np.array([[math_reward(o.text, x["answer"]) for o in out.outputs] for x, out in zip(items, outs)])
    trunc = np.mean([o.finish_reason == "length" for out in outs for o in out.outputs])
    return {"eval_pass@1": float(s.mean()), f"eval_pass@{args.eval_samples}": float(s.max(1).mean()),
            "eval_truncated": float(trunc)}


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    truncating = args.top_k > 0 or args.top_p < 1.0
    mask_replay = truncating and not args.no_mask_replay
    if args.sc and not mask_replay:
        raise SystemExit("--sc needs truncated sampling with mask replay")
    if mask_replay and args.top_k <= 0:
        raise SystemExit("mask replay needs --top-k > 0, since pure top-p can keep most of the vocab at a position")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    run = args.run_name or time.strftime("%m%d-%H%M") + f"-lag{args.lag}-{args.is_mode}" + ("-sc" if args.sc else "")
    out_dir = os.path.join("runs", run)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    levels = [int(lv) for lv in args.levels.split(",")]
    train, test = load_math(tok, args.max_model_len - args.max_new_tokens, levels)
    print(f"{len(train)} train prompts (MATH levels {args.levels}), {len(test)} eval prompts (MATH-500)", flush=True)

    n_logprobs = args.top_k if args.sc else 1
    llm_kw = dict(model=args.model, dtype="bfloat16", seed=args.seed, gpu_memory_utilization=args.gpu_mem,
                  max_model_len=args.max_model_len, enforce_eager=args.enforce_eager,
                  logprobs_mode="processed_logprobs", max_logprobs=max(20, n_logprobs),
                  limit_mm_per_prompt={"image": 0, "video": 0}, enable_sleep_mode=args.sleep)
    if mask_replay:
        llm_kw["return_sampling_mask"] = True
    if args.kv_cache_gb:
        llm_kw["kv_cache_memory_bytes"] = int(args.kv_cache_gb * 2**30)
    llm = LLM(**llm_kw)
    sp = SamplingParams(n=args.group_size, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                        max_tokens=args.max_new_tokens, logprobs=n_logprobs)
    sp_eval = SamplingParams(n=args.eval_samples, temperature=args.temperature, top_p=args.top_p,
                             top_k=args.top_k, max_tokens=args.max_new_tokens)

    device = torch.device("cuda")
    model = load_trainer(args, device)
    W = model.get_output_embeddings().weight
    named = trainable_with_ckpt_names(model, checkpoint_keys(args.model))
    opt = CPUAdamW([p for _, p in named], args.lr, args.weight_decay)
    print(f"trainer: {sum(p.numel() for _, p in named) / 1e6:.0f}M trainable params, "
          f"GPU memory in use {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    push_weights(llm, named)

    metrics_f = open(os.path.join(out_dir, "metrics.jsonl"), "a")
    samples_f = open(os.path.join(out_dir, "samples.jsonl"), "a")

    def log(rec):
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()

    if args.eval_every > 0:
        ev = evaluate(llm, test, args, sp_eval)
        log({"step": 0, **ev})
        print(f"step 0 eval {ev}", flush=True)

    batches = prompt_batches(train, args.prompts_per_step)
    queue = deque()
    step = 0
    while step < args.steps:
        t0 = time.time()
        items = next(batches)
        outs = llm.generate([{"prompt_token_ids": x["prompt_ids"]} for x in items], sp, use_tqdm=False)
        queue.append(parse_outputs(items, outs, args, mask_replay, version=step))
        t_gen = time.time() - t0
        if len(queue) <= args.lag:
            continue
        groups = queue.popleft()
        rollouts = [r for g in groups for r in g]
        kept, dropped = assign_advantages(groups, args.adv_std)

        t1 = time.time()
        if args.sleep:
            llm.sleep(level=1)
        st = train_step(model, W, opt, kept, args, mask_replay, pad_id, device) if kept else {}
        if args.sleep:
            llm.wake_up()
        t2 = time.time()
        push_weights(llm, named)
        step += 1

        lens = np.array([len(r["ids"]) for r in rollouts])
        rec = dict(step=step, lag=step - 1 - groups[0][0]["version"],
                   reward=float(np.mean([r["reward"] for r in rollouts])),
                   groups_dropped=dropped / len(groups), resp_len=float(lens.mean()),
                   truncated=float(np.mean([r["truncated"] for r in rollouts])), **st,
                   t_gen=t_gen, t_train=t2 - t1, t_sync=time.time() - t2)
        if mask_replay and kept:
            sizes = np.concatenate([r["valid"].sum(1) for r in kept])
            rec.update(frac_S1=float((sizes == 1).mean()), mean_S=float(sizes.mean()))
        if args.sc and kept:
            q = np.concatenate([r["q"] for r in kept])
            rec["sampler_entropy"] = float(-(q * np.log(np.where(q > 0, q, 1.0))).sum(1).mean())
        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
            rec.update(evaluate(llm, test, args, sp_eval))
        log(rec)
        r0 = rollouts[0]
        samples_f.write(json.dumps(dict(step=step, reward=r0["reward"], completion=r0["text"][:3000])) + "\n")
        samples_f.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)

    if args.save:
        model.save_pretrained(os.path.join(out_dir, "final"))
        tok.save_pretrained(os.path.join(out_dir, "final"))


if __name__ == "__main__":
    main()
