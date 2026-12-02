import argparse
import json
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np

from grpo import load_math
from reward import math_reward


def repeats_tail(ids, n=64):
    tail = ids[-n:]
    return len(ids) > n and any(ids[i] == tail[0] and ids[i:i + n] == tail for i in range(len(ids) - n))


def main():
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("--model", default="Qwen/Qwen3.5-0.8B")
    a("--per-level", type=int, default=32)
    a("--samples", type=int, default=4)
    a("--max-new-tokens", type=int, default=4096)
    a("--caps", default="1024,2048,3072")
    a("--gpu-mem", type=float, default=0.6)
    a("--temperature", type=float, default=1.0)
    a("--top-p", type=float, default=0.95)
    a("--top-k", type=int, default=64)
    a("--presence-penalty", type=float, default=0.0)
    a("--out", default=None)
    a("--seed", type=int, default=0)
    args = p.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    train, _ = load_math(tok, 1024, levels=(1, 2, 3, 4, 5))
    rng = np.random.default_rng(args.seed)
    items = []
    for lv in range(1, 6):
        pool = [x for x in train if x["level"] == lv]
        items += [pool[i] for i in rng.choice(len(pool), args.per_level, replace=False)]

    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, gpu_memory_utilization=args.gpu_mem,
              max_model_len=1024 + args.max_new_tokens, limit_mm_per_prompt={"image": 0, "video": 0})
    sp = SamplingParams(n=args.samples, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                        presence_penalty=args.presence_penalty, max_tokens=args.max_new_tokens)
    outs = llm.generate([{"prompt_token_ids": x["prompt_ids"]} for x in items], sp)

    rows = {lv: ([], [], [], []) for lv in range(1, 6)}
    out_f = open(args.out, "w") if args.out else None
    for x, out in zip(items, outs):
        for o in out.outputs:
            stopped = o.finish_reason == "stop"
            reward = math_reward(o.text, x["answer"]) if stopped else 0.0
            looped = repeats_tail(list(o.token_ids))
            for col, v in zip(rows[x["level"]], (len(o.token_ids), stopped, reward, looped)):
                col.append(v)
            if out_f:
                out_f.write(json.dumps(dict(level=x["level"], answer=x["answer"], reward=reward, stopped=stopped,
                                            looped=looped, n_tokens=len(o.token_ids), text=o.text)) + "\n")
    rows["all"] = tuple(sum((rows[lv][i] for lv in range(1, 6)), []) for i in range(4))

    caps = [int(c) for c in args.caps.split(",")] + [args.max_new_tokens]
    head = f"{'level':>5} {'n':>4} {'p50 len':>7} {'p90 len':>7} {'loop':>5}" + "".join(
        f" {'trunc@' + str(c):>10} {'pass1@' + str(c):>10}" for c in caps)
    print(head)
    for lv, (lens, stopped, rew, looped) in rows.items():
        lens, stopped, rew = np.array(lens), np.array(stopped), np.array(rew)
        line = (f"{lv:>5} {len(lens):>4} {np.percentile(lens, 50):>7.0f} {np.percentile(lens, 90):>7.0f}"
                f" {np.mean(looped):>5.2f}")
        for c in caps:
            fits = stopped & (lens <= c)
            line += f" {1 - fits.mean():>10.2f} {(rew * fits).mean():>10.3f}"
        print(line)


if __name__ == "__main__":
    main()
