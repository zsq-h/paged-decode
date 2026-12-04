import argparse
import json
import platform
from pathlib import Path
from string import ascii_uppercase

import torch
import transformers

from engine.model import Decoder, MODEL_ID, REVISION, load
from engine.pool import PagePool
from engine.request import Request
from bench.replay import environment


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Compare paged decode with full-prefix Hugging Face logits")
    parser.add_argument("--model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backend", default="triton", choices=["reference", "triton", "triton-wide", "triton-flash", "flashinfer"])
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--prompt-lengths", nargs="+", type=int, default=[15,31],
                        help="one initial token length per simultaneously decoded request")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-logits", action="store_true")
    parser.add_argument("--hf-incremental", action="store_true", help="also teacher-force native HF cache vs full-prefix logits")
    args = parser.parse_args()
    if args.steps < 1 or min(args.prompt_lengths) < 1:
        parser.error("steps and prompt lengths must be positive")
    torch.manual_seed(2026)
    model, tok = load(args.model, args.device)
    texts = ["请用一句话解释分页缓存。", "The capital of France is",
             "A compiler translates a program into instructions. ", "请解释太阳光如何形成彩虹。",
             "What makes two matrices compatible for multiplication? ", "树叶在秋天会变色，因为",
             "A river flows from the mountains to the sea. ", "月球绕地球运行一周需要"]
    seqs = []
    for i, n in enumerate(args.prompt_lengths):
        text = texts[i % len(texts)]
        ids = tok.encode(text, add_special_tokens=False)
        seqs.append((ids * (n // len(ids) + 1))[:n])
    capacity = sum((len(ids) + args.steps + 16) // 16 for ids in seqs)
    pool = PagePool(capacity)
    pool.free = torch.randperm(capacity).tolist()
    dec = Decoder(model, capacity, backend=args.backend, use_cuda_graph=args.cuda_graph,
                  max_graph_batch=len(seqs), max_pages_per_req=(max(args.prompt_lengths)+args.steps+15)//16)
    reqs = [Request(ascii_uppercase[i] if i < len(ascii_uppercase) else str(i), tuple(ids), args.steps + 1)
            for i, ids in enumerate(seqs)]
    logits = []
    for req in reqs:
        if not pool.admit(req):
            raise RuntimeError("validation batch exceeds the configured pool")
        logits.append(dec.prefill_logits(req, pool))
    report = dict(model=model.config._name_or_path, environment=environment(args.device,model),
                  cuda_graph=args.cuda_graph, revision=REVISION if not args.model else None,
                  source=args.model or MODEL_ID, device=args.device, backend=args.backend,
                  gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
                  dtype=str(model.dtype), torch=str(torch.__version__), transformers=transformers.__version__,
                  python=platform.python_version(), seed=2026, prompt_ids=[list(r.prompt) for r in reqs],
                  steps=[], first_top1_difference=None)
    saved = []
    hf_states = [dec.prompt_state(r.prompt) for r in reqs] if args.hf_incremental else []
    for step in range(args.steps + 1):
        next_ids = []
        for i, ids in enumerate(seqs):
            ref = model(torch.tensor([ids], device=model.device), use_cache=False, logits_to_keep=1).logits[0, -1]
            a, b = logits[i].float(), ref.float()
            delta = a - b
            ref_top, paged_top = b.argmax().item(), a.argmax().item()
            next_ids.append(ref_top)
            row = dict(step=step, id=reqs[i].id, cached=reqs[i].cached,
                       physical_pages=reqs[i].pages.copy(), ref_top1=ref_top, paged_top1=paged_top,
                       ref_gap_to_paged_top1=(b[ref_top] - b[paged_top]).item(),
                       max_abs=delta.abs().max().item(), relative_l2=(delta.norm()/b.norm().clamp_min(1e-12)).item(),
                       finite=bool(a.isfinite().all() and b.isfinite().all()))
            if hf_states:
                hf = hf_states[i][0].float()
                row.update(hf_incremental_top1=int(hf.argmax()), hf_incremental_l2=float((hf-b).norm()/b.norm()),
                           paged_vs_incremental_l2=float((a-hf).norm()/hf.norm()))
            report["steps"].append(row)
            if ref_top != paged_top and report["first_top1_difference"] is None:
                report["first_top1_difference"] = [step, reqs[i].id]
            if args.save_logits and step < 4:
                saved.append({"step": step, "id": reqs[i].id, "reference": b.cpu(), "paged": a.cpu()})
        if step < args.steps:
            for ids, token in zip(seqs, next_ids):
                ids.append(token)
            logits = dec.decode_logits(reqs, pool, next_ids)
            if hf_states:
                for i, token in enumerate(next_ids):
                    hf = model(torch.tensor([[token]],device=model.device), past_key_values=hf_states[i][1],
                               use_cache=True,logits_to_keep=1)
                    hf_states[i] = (hf.logits[0,-1],hf.past_key_values)
    for req in reqs:
        pool.release(req)
    report["free_pages_at_end"] = pool.free_count
    report["pool_capacity"] = pool.capacity
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    if saved:
        torch.save(saved, args.output.with_suffix(".pt"))
    max_l2 = max(r["relative_l2"] for r in report["steps"])
    print(f"{len(report['steps'])} comparisons, max relative L2 {max_l2:.6g}, "
          f"first top-1 difference {report['first_top1_difference']}")
    if not all(r["finite"] for r in report["steps"]) or pool.free_count != pool.capacity:
        raise SystemExit("invalid outputs or leaked pages")
    if model.dtype == torch.float32 and (max_l2 > 1e-4 or report["first_top1_difference"] is not None):
        raise SystemExit("FP32 model reference mismatch")


if __name__ == "__main__":
    main()

