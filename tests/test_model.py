import pytest
import importlib.util
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from engine.model import Decoder
from engine.pool import PagePool
from engine.request import Request
from engine.scheduler import Scheduler


@pytest.mark.parametrize("backend", ["reference", "triton"])
@torch.inference_mode()
def test_mixed_teacher_forcing_and_greedy(backend):
    if backend == "triton" and not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    device = "cuda" if backend == "triton" else "cpu"
    torch.manual_seed(37)
    cfg = Qwen2Config(vocab_size=193, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=256, use_sliding_window=False)
    model = Qwen2ForCausalLM(cfg).eval().to(device)  # FP32 fixture separates indexing from BF16 rounding.
    p = PagePool(12)
    p.free = [7, 10, 4, 11, 6, 0, 3, 8, 2, 5, 1, 9]
    dec = Decoder(model, 12, backend=backend)
    rs = [Request("short", tuple(range(15)), 21), Request("long", tuple(range(31)), 21)]
    histories = [list(r.prompt) for r in rs]
    for r in rs:
        assert p.admit(r)
        got = dec.prefill_logits(r, p)
        expected = model(torch.tensor([r.prompt], device=device)).logits[0, -1]
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    for step in range(20):
        ids = [step+40, step+80]
        got = dec.decode_logits(rs, p, ids)
        for row, token in enumerate(ids):
            histories[row].append(token)
            expected = model(torch.tensor([histories[row]], device=device)).logits[0, -1]
            torch.testing.assert_close(got[row], expected, atol=1e-4, rtol=1e-4)
            assert got[row].argmax() == expected.argmax()
    for r in rs:
        p.release(r)
    s = Scheduler(dec, p, 2, 64)
    for name, length, budget in [("A", 16, 2), ("B", 15, 7), ("C", 31, 3)]:
        s.submit(Request(name, tuple(range(length)), budget))
    for r in s.run():
        history = list(r.prompt)
        for token in r.output:
            logits = model(torch.tensor([history], device=device)).logits[0, -1]
            assert token == logits.argmax().item()
            history.append(token)
    assert p.free_count == 12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
@pytest.mark.parametrize("backend", ["triton-flash", "flashinfer"])
@torch.inference_mode()
def test_graph_bucket_switch_and_scratch(backend):
    if backend == "flashinfer" and importlib.util.find_spec("flashinfer") is None:
        pytest.skip("FlashInfer missing")
    torch.manual_seed(29)
    cfg = Qwen2Config(vocab_size=256, hidden_size=896, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=14, num_key_value_heads=2, max_position_embeddings=256,
                      use_sliding_window=False)
    model = Qwen2ForCausalLM(cfg).eval().to("cuda",dtype=torch.bfloat16)
    capacity = 24
    engines = [Decoder(model,capacity,backend=backend,use_cuda_graph=flag,max_graph_batch=4,
                       max_pages_per_req=8) for flag in (False, True)]
    states = []
    for dec in engines:
        dec.k.fill_(21)
        dec.v.fill_(-21)
        pool = PagePool(capacity)
        pool.free = list(range(0,capacity,2))+list(range(1,capacity,2))
        reqs = [Request(str(i),tuple(range(n)),8) for i,n in enumerate([15,31,17,18])]
        for r in reqs:
            assert pool.admit(r)
            r.output.append(dec.prefill(r,pool))
        states.append((pool,reqs))
    for select in [[0],[0,1],[0],[1,2,3],[0,2,3],[2]]:
        emitted = []
        for dec,(pool,reqs) in zip(engines,states):
            batch = [reqs[i] for i in select]
            result = dec.decode(batch,pool)
            emitted.append(result)
            for r,t in zip(batch,result):
                r.output.append(t)
        assert emitted[0] == emitted[1]
        for name in ("k","v"):
            # Includes valid slots, every untouched slot and every unassigned physical page.
            torch.testing.assert_close(getattr(engines[0],name),getattr(engines[1],name)[:,:capacity],atol=0,rtol=0)
    assert set(engines[1].graphs) == {1,2,4}
    assert engines[1].scratch_page == capacity
    for pool, reqs in states:
        for r in reqs:
            assert pool.release(r)
        assert pool.free_count == capacity

