from dataclasses import dataclass

import torch

from torchtitan.components.loss import Loss, compute_logprobs
from torchtitan.distributed.spmd_types import spmd_mesh_group


def _norm(value, counts):
    if counts is None:
        return value
    count = counts if counts.ndim == 0 else counts[0]
    return value * count.clamp_min(1).reciprocal()


def support_logprobs(logits, labels, temperature, support):
    z = logits.float() / temperature.unsqueeze(-1)
    valid = support >= 0
    zs = z.gather(1, support.clamp(min=0).long()).masked_fill(~valid, float("-inf"))
    logp = z.gather(1, labels.unsqueeze(1)).squeeze(1) - torch.logsumexp(zs, 1)
    with torch.no_grad():
        p = torch.softmax(zs, 1)
        entropy = -(p * torch.where(valid, torch.log_softmax(zs, 1), torch.zeros_like(zs))).sum(1)
        size = valid.sum(1).float()
    return logp, entropy, size


class PlanLoss(Loss[torch.Tensor]):
    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        is_mode: str = "mis"
        is_low: float = 0.5
        is_high: float = 2.0
        tis_cap: float = 2.0
        mask_replay: bool = True
        global_vocab_size: int | None = None

    def __init__(self, config: Config) -> None:
        if config.is_mode not in ("mis", "tis", "none"):
            raise ValueError(f"is_mode must be mis, tis or none, got {config.is_mode}")
        self.c = config

    def __call__(self, logits, labels, global_loss_token_counts=None, *, generator_logprobs, temperature,
                 advantages, loss_mask, sampling_support=None):
        c, n = self.c, global_loss_token_counts
        if sampling_support is None or not c.mask_replay:
            logp, entropy = compute_logprobs(
                logits, labels, vocab_parallel_group=spmd_mesh_group("tp"), return_entropy=True,
                global_vocab_size=c.global_vocab_size, temperature=temperature,
            )
            size = None
        else:
            if spmd_mesh_group("tp") is not None:
                raise ValueError("mask replay needs the full vocabulary on each rank (tensor parallel degree 1)")
            logp, entropy, size = support_logprobs(logits, labels, temperature, sampling_support)
        mask = loss_mask & torch.isfinite(generator_logprobs) & torch.isfinite(logp)
        log_w = torch.where(mask, logp.detach() - generator_logprobs, torch.zeros_like(logp)).clamp(-10, 10)
        w = log_w.exp()
        if c.is_mode == "mis":
            out = (w < c.is_low) | (w > c.is_high)
            weight = torch.where(out, torch.zeros_like(w), w)
        elif c.is_mode == "tis":
            out = w > c.tis_cap
            weight = w.clamp(max=c.tis_cap)
        else:
            out = torch.zeros_like(mask)
            weight = torch.ones_like(w)
        logp = torch.where(mask, logp, torch.zeros_like(logp))
        token_loss = -advantages * weight * torch.exp(logp - logp.detach())
        loss = _norm((token_loss * mask).sum(), n)
        with torch.no_grad():
            f = mask.float()
            metrics = {
                "loss/mean": loss.detach(),
                "mismatch/kl_k3/mean": _norm(((w - 1 - log_w) * f).sum(), n),
                "mismatch/abs_log_w/mean": _norm((log_w.abs() * f).sum(), n),
                "mismatch/log_w/mean": _norm((log_w * f).sum(), n),
                "mismatch/w_out_of_range/frac": _norm((out.float() * f).sum(), n),
                "bit_wise/logprob_diff/max": (log_w.abs() * f).max(),
                "trainer/entropy/mean": _norm((entropy * f).sum(), n),
            }
            if size is not None:
                metrics["mask/support_size/mean"] = _norm((size * f).sum(), n)
                metrics["mask/single/frac"] = _norm(((size == 1).float() * f).sum(), n)
        return loss, metrics
