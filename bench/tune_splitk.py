"""Compare fixed v3 configurations with preallocated workspaces and queued device timing."""
import argparse
import json
from itertools import product
from pathlib import Path

import torch

from bench.precision import FROZEN, errors, within_limits
from bench.replay import environment
from engine.attention import reference_attention
from kernels.paged_decode import paged_attention_flash


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    limits = json.loads(FROZEN.read_text())
    records = []
    for hq,hk,dim,b,n in [(14,2,64,1,2048),(14,2,64,8,2048),(28,4,128,4,2048),
                           (28,4,128,8,2048),(28,4,128,8,4096),(28,4,128,16,2048),(28,4,128,32,2048)]:
        table = torch.randperm(b*n//16,device="cuda",dtype=torch.int32).view(b,-1)
        lens = torch.full((b,),n,device="cuda",dtype=torch.int32)
        q = torch.randn(b,hq,dim,device="cuda",dtype=torch.bfloat16)
        k = torch.randn(b*n//16,16,hk,dim,device="cuda",dtype=q.dtype)
        v = torch.randn_like(k)
        ref = reference_attention(q.float(),k,v,table,lens)
        for ppt,splits,warps in product([1,2,4],[4,8],[2,4]):
            mid = torch.empty(b,hq,splits,dim,device=q.device)
            lse = torch.empty(b,hq,splits,device=q.device)
            out = torch.empty_like(q)
            def call():
                return paged_attention_flash(q,k,v,table,lens,num_splits=splits,pages_per_tile=ppt,
                                             num_warps=warps,mid_o=mid,mid_lse=lse,out=out)
            measured = errors(call(),ref)
            if not within_limits(measured,limits):
                raise ValueError((ppt,splits,warps,measured))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(16):
                    call()
            samples = []
            for _ in range(5):
                start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples.append(1000*start.elapsed_time(end)/16)
            records.append(dict(hq=hq,hk=hk,dim=dim,batch=b,length=n,pages_per_tile=ppt,
                                num_splits=splits,num_warps=warps,kernel_us=samples,**measured))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(environment=environment("cuda"),runs=records),indent=2))


if __name__ == "__main__":
    main()
