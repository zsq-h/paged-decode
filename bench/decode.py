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
    p = argparse.ArgumentParser(description="Prefill outside the timer, measure a fixed live batch of full model decode steps")
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="triton", choices=["reference","triton","triton-wide","triton-flash","flashinfer"])
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--model")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--prompt", type=int, default=512)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--profile", type=Path, help="save a separate, untimed PyTorch profiler run")
    a = p.parse_args()
    if min(a.batch,a.prompt,a.steps,a.rounds) < 1:
        p.error("sizes must be positive")
    torch.manual_seed(2026)
    model, _ = load(a.model,a.device)
    cap = a.batch*ceil_pages(a.prompt+a.steps+1,16)
    dec = Decoder(model,cap,backend=a.backend,use_cuda_graph=a.cuda_graph,max_graph_batch=a.batch,
                  max_pages_per_req=ceil_pages(a.prompt+a.steps+1,16))
    dec.warm_graphs()
    inputs = torch.randint(100,9000,(a.batch,a.prompt)).tolist()
    results = []
    for i in range(a.rounds+1):
        pool = PagePool(cap)
        batch = [Request(str(j),tuple(ids),a.steps+1) for j,ids in enumerate(inputs)]
        prep = time.perf_counter()
        for r in batch:
            if not pool.admit(r):
                raise RuntimeError("benchmark batch exceeds the configured pool")
            r.output.append(dec.prefill(r,pool))
        start = time.perf_counter()
        for _ in range(a.steps):
            for r,token in zip(batch,dec.decode(batch,pool)):
                r.output.append(token)
        end = time.perf_counter()
        for r in batch:
            pool.release(r)
        if i:
            results.append(dict(round=i, prepare_ms=1000*(start-prep), decode_ms=1000*(end-start),
                                tokens_per_s=a.batch*a.steps/(end-start)))
    data = dict(environment=environment(a.device,model), backend=a.backend, cuda_graph=a.cuda_graph, dtype=str(model.dtype),
                seed=2026, batch=a.batch, prompt=a.prompt, steps=a.steps, runs=results)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(data,indent=2),encoding="utf8")
    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        activities = [ProfilerActivity.CPU]
        if model.device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        pool = PagePool(cap)
        batch = [Request(str(j),tuple(ids),a.steps+1) for j,ids in enumerate(inputs)]
        for r in batch:
            if not pool.admit(r):
                raise RuntimeError("profile batch exceeds the configured pool")
            r.output.append(dec.prefill(r,pool))
        with profile(activities=activities, record_shapes=True) as prof:
            for _ in range(min(4,a.steps)):
                for r,token in zip(batch,dec.decode(batch,pool)):
                    r.output.append(token)
        for r in batch:
            pool.release(r)
        a.profile.parent.mkdir(parents=True,exist_ok=True)
        prof.export_chrome_trace(str(a.profile))
        events = json.loads(a.profile.read_text(encoding="utf8"))["traceEvents"]
        steps = min(4, a.steps)
        counts = {label:sum(1 for ev in events if predicate(ev)) for label,predicate in {
            "graph_launch":lambda e:e.get("cat") in ("cuda_runtime","cuda_driver") and e.get("name") in ("cudaGraphLaunch","cuGraphLaunch"),
            "host_kernel_launch":lambda e:e.get("cat") in ("cuda_runtime","cuda_driver") and "LaunchKernel" in e.get("name",""),
            "gpu_kernel_events":lambda e:e.get("cat")=="kernel"}.items()}
        a.profile.with_suffix(".counts.json").write_text(json.dumps(dict(steps=steps, counts=counts,
            per_step={k:v/steps for k,v in counts.items()}), indent=2),encoding="utf8")
    print(a.output)


if __name__ == "__main__":
    main()

