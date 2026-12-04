import argparse
import json
import time
from pathlib import Path

import torch

from bench.replay import environment
from bench.precision import FROZEN, errors, within_limits
from engine.attention import FlashDecode, reference_attention
from kernels.paged_decode import paged_attention, paged_attention_flash


def main():
    p = argparse.ArgumentParser(description="Single-layer paged Attention CUDA event measurements")
    p.add_argument("--lengths", type=int, nargs="+", default=[128,512,2048])
    p.add_argument("--batches", type=int, nargs="+", default=[1,4,8])
    p.add_argument("--backends", nargs="+", choices=["triton","triton-wide","triton-flash","flashinfer"], default=["triton","flashinfer"])
    p.add_argument("--hq", type=int, default=14)
    p.add_argument("--hk", type=int, default=2)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--cuda-graph", action="store_true", help="time queued device work by capturing repeated calls")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(*a.lengths,*a.batches,a.rounds,a.iterations) < 1:
        p.error("shape and timing parameters must be positive")
    torch.manual_seed(2026)
    if min(a.hq, a.hk, a.dim) < 1 or a.hq % a.hk:
        p.error("invalid attention dimensions")
    torch.backends.cuda.matmul.allow_tf32 = False
    limits = json.loads(FROZEN.read_text(encoding="utf8"))
    rows = []
    dtype,device = torch.bfloat16,"cuda"
    for b in a.batches:
        for n in a.lengths:
            count = (n+15)//16
            ids = torch.randperm(b*count).reshape(b,count)
            pages = ids.tolist()
            table = ids.to(device=device,dtype=torch.int32)
            lens = torch.full((b,),n,device=device,dtype=torch.int32)
            q = torch.randn(b,a.hq,a.dim,device=device,dtype=dtype)
            k = torch.randn(b*count,16,a.hk,a.dim,device=device,dtype=dtype)
            v = torch.randn_like(k)
            ref = reference_attention(q.float(),k,v,table,lens)
            for backend in a.backends:
                flash = FlashDecode(device) if backend == "flashinfer" else None
                def run():
                    if flash:
                        return flash.run(q,k,v)
                    if backend == "triton-flash":
                        return paged_attention_flash(q,k,v,table,lens)
                    return paged_attention(q,k,v,table,lens,pages_per_tile=4 if backend=="triton-wide" else 1)
                def plan():
                    if flash:
                        flash.plan(pages,[n]*b,16,a.hq,a.hk,a.dim,dtype)
                plan()
                result = run().float()
                measured = errors(result, ref)
                if not within_limits(measured, limits):
                    raise ValueError(f"{backend} batch={b} length={n} exceeds frozen limits: {measured}")
                graph = None
                captured_plan_us = []
                if a.cuda_graph:
                    # Keep the captured wrapper's last plan and its index buffers alive.
                    for _ in range(a.rounds):
                        torch.cuda.synchronize()
                        before = time.perf_counter()
                        plan()
                        torch.cuda.synchronize()
                        captured_plan_us.append((time.perf_counter()-before)*1e6 if flash else 0.)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        for _ in range(a.iterations):
                            run()
                for i in range(a.rounds):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    if graph is None:
                        plan()
                    torch.cuda.synchronize()
                    plan_us = (time.perf_counter()-start)*1e6 if flash else 0.
                    if graph is not None:
                        plan_us = captured_plan_us[i]
                    first,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    first.record()
                    if graph is None:
                        for _ in range(a.iterations):
                            run()
                    else:
                        graph.replay()
                    end.record()
                    end.synchronize()
                    us = first.elapsed_time(end)*1000/a.iterations
                    bw = 2*b*n*a.hk*a.dim*k.element_size()/(1000*us)
                    rows.append(dict(backend=backend,batch=b,length=n,round=i+1,
                                     hq=a.hq,hk=a.hk,dim=a.dim,kernel_us=us,effective_bw_gb_s=bw,
                                     a100_peak_fraction=bw/1555,
                                     plan_us=plan_us,**measured))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(environment=environment(device),seed=2026,bf16_limits=limits,
                                         cuda_graph=a.cuda_graph,iterations=a.iterations,runs=rows),indent=2),
                        encoding="utf8")


if __name__ == "__main__":
    main()

