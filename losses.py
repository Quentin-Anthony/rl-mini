import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def support_logits(h, W, support, temperature):
    Ws = F.embedding(support, W)
    return torch.einsum("nd,nkd->nk", h, Ws).float() / temperature


def masked_logp(z, valid, target_idx):
    z = z.masked_fill(~valid, float("-inf"))
    return z.gather(1, target_idx[:, None]).squeeze(1) - torch.logsumexp(z, dim=1)


def centered_score(z, valid, target_idx, q):
    z = z.masked_fill(~valid, 0.0)
    return z.gather(1, target_idx[:, None]).squeeze(1) - (q * z).sum(dim=1)


def _support_chunk(h, W, support, valid, target_idx, q, temperature, use_sc):
    z = support_logits(h, W, support, temperature)
    logp = masked_logp(z, valid, target_idx)
    sc = centered_score(z, valid, target_idx, q) if use_sc else torch.zeros_like(logp)
    return logp, sc


def _full_chunk(h, W, targets, temperature):
    logits = (h @ W.T).float() / temperature
    return logits.gather(1, targets[:, None]).squeeze(1) - torch.logsumexp(logits, dim=1)


def token_logps(h, W, targets, temperature, chunk, support=None, valid=None, target_idx=None, q=None, use_sc=False):
    logps, scs = [], []
    for i in range(0, h.shape[0], chunk):
        s = slice(i, i + chunk)
        if support is None:
            logps.append(checkpoint(_full_chunk, h[s], W, targets[s], temperature, use_reentrant=False))
        else:
            qs = q[s] if q is not None else None
            lp, sc = checkpoint(_support_chunk, h[s], W, support[s], valid[s], target_idx[s], qs, temperature,
                                use_sc, use_reentrant=False)
            logps.append(lp)
            scs.append(sc)
    return torch.cat(logps), (torch.cat(scs) if use_sc else None)


def policy_loss(logp, prox_logp, behav_logp, adv, cfg, sc=None):
    log_w = prox_logp - behav_logp
    w = log_w.exp()
    if cfg.is_mode == "mis":
        out_of_range = (w < cfg.is_low) | (w > cfg.is_high)
        weight = w.masked_fill(out_of_range, 0.0)
    elif cfg.is_mode == "tis":
        out_of_range = w > cfg.tis_cap
        weight = w.clamp(max=cfg.tis_cap)
    else:
        out_of_range = torch.zeros_like(w, dtype=torch.bool)
        weight = torch.ones_like(w)
    r = (logp - prox_logp).exp()
    clipped = ((adv >= 0) & (r > 1 + cfg.clip_high)) | ((adv < 0) & (r < 1 - cfg.clip_low))
    if sc is None:
        loss = torch.maximum(-adv * r, -adv * r.clamp(1 - cfg.clip_low, 1 + cfg.clip_high)) * weight
    else:
        loss = -(adv * weight * r * ~clipped).detach() * sc
    stats = {
        "kl_k3": (w - 1 - log_w).detach(),
        "abs_log_w": log_w.abs().detach(),
        "mean_log_w": log_w.detach(),
        "w_out_of_range": out_of_range.float(),
        "clip_frac": clipped.float(),
    }
    return loss, stats
