"""Compare Attention backends at every layer on the same real first-step Qwen7B Q/K/V."""
import json
import os
from pathlib import Path

import torch
from bench.precision import errors
from engine.attention import FlashDecode, reference_attention
from engine.model import Decoder, load
from engine.pool import PagePool
from engine.request import Request
from kernels.paged_decode import paged_attention_flash


@torch.inference_mode()
def main():
    dest = Path("results/a100-v2")
    source = json.loads((dest/"7b-triton-flash-short-graph.json").read_text())
    model, _ = load(os.environ.get("LARGE_MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    dec = Decoder(model, 16, backend="reference")
    pool = PagePool(16)
    batch = [Request(str(i),tuple(prompt),3) for i,prompt in enumerate(source["prompt_ids"])]
    ids = []
    for req in batch:
        assert pool.admit(req)
        ids.append(dec.prefill(req,pool))
    flash = FlashDecode("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    records = []
    def compare(q,k,v,table,lens):
        ref = reference_attention(q.float(),k,v,table,lens)
        flash.plan(table.tolist(),lens.tolist(),16,28,4,128,q.dtype)
        f = flash.run(q,k,v)
        tr = paged_attention_flash(q,k,v,table,lens,num_splits=8,pages_per_tile=1)
        records.append(dict(layer=len(records),flashinfer=errors(f,ref),triton_flash=errors(tr,ref),
                            q_abs_max=float(q.abs().max())))
        return ref.to(q.dtype)
    dec.attend = compare
    dec.decode_logits(batch,pool,ids)
    (dest/"7b-layer-diagnostic.json").write_text(json.dumps(dict(lengths=[r.cached for r in batch],
        source="same logical Q/K/V on the FP32 eager-Attention trajectory; first teacher-forced decode step",
        layers=records),indent=2))


if __name__=="__main__":
    main()
