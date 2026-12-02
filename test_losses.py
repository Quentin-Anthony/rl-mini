import math
import random
from types import SimpleNamespace

import numpy as np
import torch

from losses import centered_score, masked_logp, policy_loss, support_logits, token_logps
from reward import last_boxed, math_reward

CFG = SimpleNamespace(is_mode="mis", is_low=0.5, is_high=2.0, tis_cap=2.0, clip_low=0.2, clip_high=0.28)


def test_mask_replay_matches_vllm_formula():
    torch.manual_seed(0)
    V, N, K = 50, 7, 5
    logits = torch.randn(N, V)
    sup = torch.stack([torch.randperm(V)[:K] for _ in range(N)])
    valid = torch.ones(N, K, dtype=torch.bool)
    valid[0, 3:] = False
    tgt = torch.zeros(N, dtype=torch.long)
    ours = masked_logp(logits.gather(1, sup), valid, tgt)
    for i in range(N):
        keep = torch.zeros(V, dtype=torch.bool)
        keep[sup[i][valid[i]]] = True
        ref = torch.log_softmax(logits[i].masked_fill(~keep, float("-inf")), 0)[sup[i, 0]]
        assert torch.allclose(ours[i], ref, atol=1e-6)


def test_singleton_support_gives_zero_grad():
    z = torch.randn(1, 4, requires_grad=True)
    valid = torch.tensor([[True, False, False, False]])
    lp = masked_logp(z, valid, torch.tensor([0]))
    lp.sum().backward()
    assert lp.item() == 0.0 and torch.all(z.grad == 0)


def test_centered_score_gradient_is_score_minus_sampler_expectation():
    torch.manual_seed(1)
    K = 6
    z = torch.randn(1, K, requires_grad=True)
    valid = torch.ones(1, K, dtype=torch.bool)
    q = torch.softmax(torch.randn(1, K), 1)
    y = 2
    centered_score(z, valid, torch.tensor([y]), q).sum().backward()
    expected = torch.nn.functional.one_hot(torch.tensor(y), K).float() - q[0]
    assert torch.allclose(z.grad[0], expected, atol=1e-6)


def test_token_logps_chunked_matches_direct():
    torch.manual_seed(2)
    V, N, d, K = 40, 11, 8, 6
    h, W = torch.randn(N, d), torch.randn(V, d)
    tgt = torch.randint(0, V, (N,))
    full, _ = token_logps(h, W, tgt, 1.0, chunk=3)
    assert torch.allclose(full, torch.log_softmax(h @ W.T, 1).gather(1, tgt[:, None]).squeeze(1), atol=1e-5)
    sup = torch.stack([torch.cat([tgt[i:i + 1], torch.tensor([t for t in torch.randperm(V).tolist()
                                                              if t != tgt[i]][:K - 1])]) for i in range(N)])
    valid = torch.ones(N, K, dtype=torch.bool)
    lp, _ = token_logps(h, W, tgt, 1.0, chunk=4, support=sup, valid=valid, target_idx=torch.zeros(N, dtype=torch.long))
    z = support_logits(h, W, sup, 1.0)
    assert torch.allclose(lp, torch.log_softmax(z, 1)[:, 0], atol=1e-5)


def test_policy_loss_on_policy_is_plain_policy_gradient():
    torch.manual_seed(3)
    z = torch.randn(5, 4, requires_grad=True)
    valid = torch.ones(5, 4, dtype=torch.bool)
    tgt = torch.zeros(5, dtype=torch.long)
    logp = masked_logp(z, valid, tgt)
    adv = torch.tensor([1.0, -1.0, 0.5, 0.0, 2.0])
    loss, st = policy_loss(logp, logp.detach(), logp.detach(), adv, CFG)
    loss.sum().backward()
    g = z.grad.clone()
    z.grad = None
    (-(adv * masked_logp(z, valid, tgt))).sum().backward()
    assert torch.allclose(g, z.grad, atol=1e-6)
    assert st["kl_k3"].abs().max() < 1e-6 and st["clip_frac"].sum() == 0


def test_score_centered_loss_gradient():
    torch.manual_seed(4)
    z = torch.randn(3, 5, requires_grad=True)
    valid = torch.ones(3, 5, dtype=torch.bool)
    tgt = torch.tensor([0, 1, 2])
    q = torch.softmax(torch.randn(3, 5), 1)
    logp = masked_logp(z, valid, tgt)
    sc = centered_score(z, valid, tgt, q)
    adv = torch.tensor([1.0, -2.0, 0.5])
    loss, _ = policy_loss(logp, logp.detach(), logp.detach(), adv, CFG, sc)
    loss.sum().backward()
    expected = -adv[:, None] * (torch.nn.functional.one_hot(tgt, 5).float() - q)
    assert torch.allclose(z.grad, expected, atol=1e-6)


def test_mis_and_tis_weights():
    logp = torch.zeros(4)
    behav = torch.log(torch.tensor([1 / 0.4, 1 / 1.5, 1 / 3.0, 1.0]))
    adv = torch.ones(4)
    loss, st = policy_loss(logp, logp, behav, adv, CFG)
    assert torch.allclose(loss, torch.tensor([0.0, -1.5, 0.0, -1.0]))
    assert st["w_out_of_range"].tolist() == [1.0, 0.0, 1.0, 0.0]
    tis = SimpleNamespace(**{**vars(CFG), "is_mode": "tis"})
    loss, _ = policy_loss(logp, logp, behav, adv, tis)
    assert torch.allclose(loss, torch.tensor([-0.4, -1.5, -2.0, -1.0]))


def test_reward():
    assert last_boxed(r"so $x = \boxed{\frac{1}{2}}$.") == r"\frac{1}{2}"
    assert last_boxed(r"\boxed{1} then \boxed{\{a, b\}}") == r"\{a, b\}"
    assert last_boxed("no answer") is None
    assert math_reward(r"... \boxed{\dfrac{1}{2}}", r"\frac{1}{2}") == 1.0
    assert math_reward(r"... \boxed{3}", "4") == 0.0


def _fake_generate(model, items, n, max_new, top_k, top_p, device):
    model.eval()
    outs = []
    with torch.no_grad():
        for x in items:
            completions = []
            for _ in range(n):
                ids, lps, masks = [], [], []
                for _ in range(max_new):
                    seq = torch.tensor([x["prompt_ids"] + ids], device=device)
                    logits = model(input_ids=seq).logits[0, -1].float()
                    top = torch.topk(logits, top_k)
                    p = torch.softmax(top.values, 0)
                    keep = (torch.cumsum(p, 0) - p) < top_p
                    cand, pk = top.indices[keep], p[keep] / p[keep].sum()
                    t = int(cand[torch.multinomial(pk, 1)])
                    ids.append(t)
                    masks.append(cand.tolist())
                    lps.append({int(c): SimpleNamespace(logprob=math.log(float(v))) for c, v in zip(cand, pk)})
                completions.append(SimpleNamespace(token_ids=ids, logprobs=lps, text="", finish_reason="length",
                                                   sampling_mask=SimpleNamespace(token_ids=masks)))
            outs.append(SimpleNamespace(outputs=completions))
    model.train()
    return outs


def _tiny_qwen2():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg)


def _tiny_qwen3_5():
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    tc = dict(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
              linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
              full_attention_interval=4, tie_word_embeddings=True)
    vc = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=4,
              spatial_merge_size=2, temporal_patch_size=2)
    return Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=tc, vision_config=vc, tie_word_embeddings=True))


def _tiny_run(build, extra_args, device="cpu"):
    import grpo
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    model = build().to(device=device, dtype=torch.bfloat16)
    model.config.use_cache = False
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    for n, p in model.named_parameters():
        p.requires_grad_("visual" not in n)
    W = model.get_output_embeddings().weight
    args = grpo.parse_args(["--top-k", "8", "--group-size", "4", "--tokens-per-microbatch", "64",
                            "--logit-chunk", "16", "--lr", "1e-3", "--is-high", "3.0"] + extra_args)
    vocab = W.shape[0]
    items = [dict(prompt_ids=torch.randint(0, vocab, (5,)).tolist(), answer="1") for _ in range(3)]
    outs = _fake_generate(model, items, args.group_size, 6, args.top_k, args.top_p, device)
    groups = grpo.parse_outputs(items, outs, args, mask_replay=True, version=0)
    for g in groups:
        for i, r in enumerate(g):
            r["reward"] = float(i % 2)
    kept, dropped = grpo.assign_advantages(groups, False)
    assert dropped == 0 and len(kept) == 12
    params = [p for p in model.parameters() if p.requires_grad]
    opt = grpo.CPUAdamW(params, args.lr, 0.0)
    before = [m.clone() for m in opt.master]
    st = grpo.train_step(model, W, opt, kept, args, True, 0, torch.device(device))
    moved = sum(not torch.equal(b, m) for b, m in zip(before, opt.master))
    return st, moved, len(params)


def test_train_step_tiny_qwen2():
    st, moved, n = _tiny_run(_tiny_qwen2, [])
    assert st["kl_k3"] < 1e-3 and st["w_out_of_range"] == 0, st
    assert moved == n and st["tokens"] == 72 and st["grad_norm"] > 0, (st, moved, n)


def test_train_step_tiny_qwen3_5_sc_and_minibatches():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st, moved, n = _tiny_run(_tiny_qwen3_5, ["--sc", "--minibatches", "2"], device)
    assert st["kl_k3"] < 1e-3 and st["tokens"] == 72, st
    assert moved >= n - 2, (st, moved, n)


def test_checkpoint_name_mapping():
    import grpo
    model = _tiny_qwen3_5()
    for n, p in model.named_parameters():
        p.requires_grad_("visual" not in n)
    keys = {n for n, _ in model.named_parameters()}
    named = grpo.trainable_with_ckpt_names(model, keys)
    assert all(n.startswith("model.language_model.") for n, _ in named) and len(named) == sum(
        p.requires_grad for p in model.parameters())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
