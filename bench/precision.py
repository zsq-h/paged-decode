"""Calibrate BF16 Attention with FlashInfer, then check disjoint inputs using frozen limits."""
import argparse
import json
from pathlib import Path

import torch

from bench.replay import environment
from engine.attention import FlashDecode
from kernels.paged_decode import paged_attention, paged_attention_flash


FROZEN = Path(__file__).with_name("bf16_limits.json")


def errors(result, reference):
    delta = result.float() - reference
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite Attention output or reference")
    per_request = delta.flatten(1).norm(dim=1) / reference.flatten(1).norm(dim=1).clamp_min(1e-12)
    return dict(max_abs=delta.abs().max().item(), relative_l2=per_request.max().item())


def within_limits(measured, limits):
    return all(measured[key] <= limits[key] for key in ("max_abs", "relative_l2"))


def make_case(lengths, seed, hq=14, hk=2, dim=64):
    # Generate from logical tokens. The dense FP32 oracle never reads the page table.
    rng = torch.Generator().manual_seed(seed)
    def normal(*shape):
        return torch.randn(*shape, generator=rng).to(dtype=torch.bfloat16, device="cuda")

    counts = [(n+15)//16 for n in lengths]
    physical = torch.randperm(sum(counts), generator=rng).split(counts)
    pages = [row.tolist() for row in physical]
    table = torch.tensor([p+[0]*(max(counts)-len(p)) for p in pages], device="cuda", dtype=torch.int32)
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    q = normal(len(lengths), hq, dim)
    k = torch.full((sum(counts), 16, hk, dim), 1000., device="cuda", dtype=q.dtype)
    v = torch.full_like(k, -1000.)
    expected = []
    for i, n in enumerate(lengths):
        keys, vals = normal(n, hk, dim), normal(n, hk, dim)
        pos = torch.arange(n, device="cuda")
        page = table[i, pos//16].long()
        k[page, pos%16], v[page, pos%16] = keys, vals
        dense_k = keys.float().repeat_interleave(hq//hk, dim=1).transpose(0, 1)
        dense_v = vals.float().repeat_interleave(hq//hk, dim=1).transpose(0, 1)
        weights = ((q[i].float()[:, None] @ dense_k.transpose(1, 2)) * dim**-0.5).softmax(-1)
        expected.append((weights @ dense_v).squeeze(1))
    return q, k, v, table, lens, pages, torch.stack(expected)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", type=Path, metavar="NEW_LIMITS")
    mode.add_argument("--limits", type=Path, metavar="FROZEN_LIMITS")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    lengths = [[1, 15, 16, 17, 31, 32, 33, 129], [64, 127, 128, 511, 512, 1024, 2016, 2048]]
    if a.calibrate:
        seeds, backends = [211, 223, 227, 229], ["flashinfer"]
        limits = None
    else:
        seeds, backends = [331, 337, 347, 349, 353, 359], ["flashinfer", "triton", "triton-wide",
                                                                  "triton-flash-1", "triton-flash-2", "triton-flash-4"]
        limits = json.loads(a.limits.read_text(encoding="utf8"))
        lengths += [[2, 63, 65, 255, 513, 1023, 1025, 2047]]
    flash = FlashDecode("cuda")
    records = []
    for seed in seeds:
        for group, shape in enumerate(lengths):
            case_seed = seed*10 + group
            q, k, v, table, lens, pages, ref = make_case(shape, case_seed)
            for name in backends:
                if name == "flashinfer":
                    flash.plan(pages, shape, 16, 14, 2, 64, q.dtype)
                    actual = flash.run(q, k, v)
                elif name.startswith("triton-flash-"):
                    splits = 8
                    mid = torch.full((len(shape), 14, splits, 64), float("nan"), device=q.device)
                    actual = paged_attention_flash(q,k,v,table,lens,pages_per_tile=int(name[-1]),
                                                   num_splits=splits,mid_o=mid)
                else:
                    actual = paged_attention(q, k, v, table, lens, pages_per_tile=4 if name=="triton-wide" else 1)
                e = errors(actual, ref)
                records.append(dict(seed=case_seed, lengths=shape, backend=name, **e,
                                    passed=within_limits(e, limits) if limits else None))
    if a.calibrate:
        # Rule fixed before evaluating either Triton backend.
        limits = dict(max_abs=max(1/128, 2*max(r["max_abs"] for r in records)),
                      relative_l2=max(1/256, 2*max(r["relative_l2"] for r in records)),
                      source="FlashInfer BF16 vs logical FP32, TF32 off, normal unit-scale inputs",
                      rule="twice calibration maximum, floors 1/128 absolute and 1/256 per-request relative L2",
                      seeds=seeds)
        a.calibrate.parent.mkdir(parents=True, exist_ok=True)
        a.calibrate.write_text(json.dumps(limits, indent=2)+"\n", encoding="utf8")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(environment=environment("cuda"), limits=limits, runs=records), indent=2),
                        encoding="utf8")
    if any(r["passed"] is False for r in records):
        raise SystemExit(f"frozen limits exceeded; see {a.output}")


if __name__ == "__main__":
    main()
