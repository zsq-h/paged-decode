"""Isolate synchronized, per-request model prefill and paged KV installation times."""
import argparse
import json
import time
from pathlib import Path

import torch

from bench.replay import environment
from engine.model import Decoder, load
from engine.pool import PagePool, ceil_pages
from engine.request import Request


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model")
    p.add_argument("--lengths", type=int, nargs="+", default=[128, 1024, 2016])
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(*a.lengths, a.rounds) < 1:
        p.error("lengths and rounds must be positive")
    model, _ = load(a.model)
    weights_bytes = sum(p.numel()*p.element_size() for p in model.parameters())
    cap = ceil_pages(max(a.lengths)+1, 16)
    dec = Decoder(model, cap, backend="triton")
    pool = PagePool(cap)
    rng = torch.Generator().manual_seed(2026)
    runs = []
    for length in a.lengths:
        prompt = tuple(torch.randint(100, 9000, (length,), generator=rng).tolist())
        for rep in range(a.rounds+1):
            req = Request("probe", prompt, 1)
            if not pool.admit(req):
                raise RuntimeError("invalid capacity")
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            state = dec.prompt_state(prompt)
            torch.cuda.synchronize()
            split = time.perf_counter()
            prefill_peak = torch.cuda.max_memory_allocated()
            prefill_reserved = torch.cuda.max_memory_reserved()
            cache_bytes = sum(t.numel()*t.element_size() for i in range(dec.k.size(0)) for t in state[1][i])
            torch.cuda.reset_peak_memory_stats()
            install_start = time.perf_counter()
            dec.install_prompt(req, pool, state)
            torch.cuda.synchronize()
            finish = time.perf_counter()
            if rep:
                runs.append(dict(length=length, round=rep, prefill_ms=(split-start)*1000,
                                 kv_install_ms=(finish-install_start)*1000, kv_bytes=dec.bytes_per_token*length,
                                 dense_cache_bytes=cache_bytes, baseline_allocated=baseline,
                                 prefill_peak_allocated=prefill_peak, prefill_peak_reserved=prefill_reserved,
                                 install_peak_allocated=torch.cuda.max_memory_allocated(),
                                 install_peak_reserved=torch.cuda.max_memory_reserved()))
            del state
            if req.cached != length or not pool.release(req) or pool.free_count != cap:
                raise RuntimeError("incorrect KV length or unreleased pages")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(environment=environment("cuda"), model_path=a.model,
                                        seed=2026, dtype=str(model.dtype), weights_bytes=weights_bytes,
                                        page_pool_bytes=cap*16*dec.bytes_per_token, runs=runs), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
