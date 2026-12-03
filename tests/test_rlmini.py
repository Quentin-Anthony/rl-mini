import asyncio
import shutil
from types import SimpleNamespace

import pytest
import torch

from rlmini.local import LocalTransport, _Actor, _Handle
from rlmini.loss import PlanLoss, support_logprobs
from rlmini.tasks import CodeSample, RewardTests, RewardVerilog, VerilogSample, last_block, last_boxed, run_python


def _rollout(text):
    return SimpleNamespace(turns=[SimpleNamespace(completion_message={"content": text})])


def test_support_logprobs_matches_renormalized_softmax():
    torch.manual_seed(0)
    logits = torch.randn(5, 50)
    support = torch.full((5, 8), -1)
    for i in range(5):
        k = i + 1
        support[i, :k] = torch.topk(logits[i], k).indices
    labels = support[:, 0]
    t = torch.full((5,), 0.7)
    logp, _, size = support_logprobs(logits, labels, t, support)
    for i in range(5):
        z = logits[i, support[i, : i + 1]] / 0.7
        assert torch.allclose(logp[i], torch.log_softmax(z, 0)[0], atol=1e-6)
    assert size.tolist() == [1, 2, 3, 4, 5]
    assert logp[0].item() == 0.0


def _loss(mode, logits, labels, behav, adv, support=None):
    fn = PlanLoss(PlanLoss.Config(is_mode=mode))
    n = len(labels)
    return fn(logits, labels, torch.tensor(n), generator_logprobs=behav, temperature=torch.ones(n),
              advantages=adv, loss_mask=torch.ones(n, dtype=torch.bool), sampling_support=support)


def test_mis_and_tis_weights_and_gradient():
    torch.manual_seed(0)
    logits = torch.randn(4, 10, requires_grad=True)
    labels = torch.tensor([1, 2, 3, 4])
    logp = torch.log_softmax(logits.detach(), 1).gather(1, labels[:, None]).squeeze(1)
    w = torch.tensor([0.4, 1.5, 3.0, 1.0])
    behav = logp - w.log()
    adv = torch.tensor([1.0, -1.0, 1.0, 1.0])
    loss, st = _loss("mis", logits, labels, behav, adv)
    loss.backward()

    def reference(weight):
        leaf = logits.detach().clone().requires_grad_()
        logp_leaf = torch.log_softmax(leaf, 1).gather(1, labels[:, None]).squeeze(1)
        (-(adv * weight) * logp_leaf).sum().div(4).backward()
        return leaf.grad

    assert torch.allclose(logits.grad, reference(torch.tensor([0.0, 1.5, 0.0, 1.0])), atol=1e-6)
    assert torch.isclose(st["mismatch/w_out_of_range/frac"], torch.tensor(0.5))
    logits.grad = None
    _loss("tis", logits, labels, behav, adv)[0].backward()
    assert torch.allclose(logits.grad, reference(torch.tensor([0.4, 1.5, 2.0, 1.0])), atol=1e-6)


def test_mask_replay_has_zero_gradient_on_single_candidates():
    logits = torch.randn(3, 6, requires_grad=True)
    support = torch.tensor([[2, -1], [1, 4], [5, -1]])
    labels = support[:, 0]
    behav = torch.zeros(3)
    behav[1] = support_logprobs(logits.detach(), labels, torch.ones(3), support)[0][1]
    loss, st = _loss("mis", logits, labels, behav, torch.ones(3), support)
    loss.backward()
    assert logits.grad[0].abs().sum() == 0 and logits.grad[2].abs().sum() == 0
    assert logits.grad[1].abs().sum() > 0
    assert torch.isclose(st["mask/single/frac"], torch.tensor(2 / 3))


def test_local_transport_roundtrip():
    trainer_sd = {"w": torch.randn(3, 4), "b": torch.randn(4)}
    layout = {k: SimpleNamespace(shape=v.shape, dtype=torch.bfloat16) for k, v in trainer_sd.items()}
    src, dst = LocalTransport(LocalTransport.Config()), LocalTransport(LocalTransport.Config())
    token = src.register_trainer_source(trainer_sd, generator_rank_layouts=[layout],
                                        transfer_dtype=torch.bfloat16, preserve_dtype_keys=frozenset())
    prefetched = {k: torch.zeros(v.shape, dtype=torch.bfloat16) for k, v in trainer_sd.items()}
    dst.connect_generator(prefetched, sources=[token], rank=0, generator_index=0)
    src.stage(trainer_sd)
    asyncio.run(dst.read())
    model = {k: torch.zeros(v.shape, dtype=torch.bfloat16) for k, v in trainer_sd.items()}
    dst.copy_prefetched_(model)
    for k in trainer_sd:
        assert torch.equal(model[k], trainer_sd[k].to(torch.bfloat16))


class _Counter:
    def __init__(self):
        self.n = 0

    def add(self, k):
        self.n += k
        return self.n

    async def get(self):
        return self.n


def test_local_actor_calls():
    async def go():
        actor = _Actor("c", _Counter)
        h = _Handle(actor)
        assert await h.add.call_one(2) == 2
        assert (await h.add.call(3)).get(0) == 5
        assert await h.get.choose() == 5
        h.add.broadcast(1)
        await asyncio.sleep(0.1)
        for reply in h.get.stream():
            assert await reply == 6
        actor.stop()

    asyncio.run(go())


def test_rewards():
    assert last_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert last_block("x\n```python\na=1\n```\n```python\nb=2\n```", "python") == "b=2\n"
    assert run_python("print(1+1)")[1].strip() == "2"
    assert run_python("while True: pass", timeout=1)[0] == -1
    sample = CodeSample(prompt="", tests="assert f(2) == 4")
    good = _rollout("```python\ndef f(x):\n    return x * 2\n```")
    bad = _rollout("```python\ndef f(x):\n    return x\n```")
    fn = RewardTests(RewardTests.Config())
    assert asyncio.run(fn(good, sample)) == 1.0
    assert asyncio.run(fn(bad, sample)) == 0.0


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog not installed")
def test_verilog_reward():
    ref = "module RefModule(input a, input b, output y); assign y = a & b; endmodule\n"
    test = """module tb();
  reg a, b; wire y_ref, y_dut; integer errors = 0, i;
  RefModule r(.a(a), .b(b), .y(y_ref)); TopModule d(.a(a), .b(b), .y(y_dut));
  initial begin
    for (i = 0; i < 4; i = i + 1) begin {a, b} = i; #1; if (y_ref !== y_dut) errors = errors + 1; end
    $display("Mismatches: %1d in %1d samples", errors, 4); $finish;
  end
endmodule
"""
    sample = VerilogSample(prompt="", ref=ref, test=test)
    fn = RewardVerilog(RewardVerilog.Config())
    good = _rollout("```verilog\nmodule TopModule(input a, input b, output y); assign y = a & b; endmodule\n```")
    bad = _rollout("```verilog\nmodule TopModule(input a, input b, output y); assign y = a | b; endmodule\n```")
    assert asyncio.run(fn(good, sample)) == 1.0
    assert asyncio.run(fn(bad, sample)) == 0.0


def test_finished_request_reads_support_from_topk_logprobs():
    engine = pytest.importorskip("torchtitan.rl.generator.vllm.engine")
    inf = float("inf")
    lp = SimpleNamespace(
        start_indices=[0, 4], end_indices=[4, 8],
        token_ids=[7, 7, 3, 9, 2, 5, 2, 8],
        logprobs=[-0.1, -0.1, -2.4, -inf, -1.5, -0.3, -1.5, -inf],
    )
    out = SimpleNamespace(token_ids=[7, 2], logprobs=lp, finish_reason="stop")
    req = SimpleNamespace(outputs=[out], request_id="r", metrics=None, num_cached_tokens=0)
    f = engine._finished_request(req)
    assert f.token_logprobs == [-0.1, -1.5]
    assert f.support == [[7, 3], [2, 5]]
    lp0 = SimpleNamespace(start_indices=[0, 1], end_indices=[1, 2], token_ids=[7, 2], logprobs=[-0.1, -1.5])
    f0 = engine._finished_request(SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7, 2], logprobs=lp0, finish_reason="stop")],
                                                  request_id="r", metrics=None, num_cached_tokens=0))
    assert f0.support is None and f0.token_logprobs == [-0.1, -1.5]
