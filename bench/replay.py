import argparse
import csv
import json
import math
import platform
import random
import statistics
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from engine.model import Decoder, MODEL_ID, REVISION, load
from engine.pool import PagePool, ceil_pages
from engine.request import Request
from engine.scheduler import Scheduler

POLICIES = {"A": ("triton", True, True), "B": ("triton", True, False),
            "C": ("triton", False, False), "D": ("flashinfer", False, False),
            "E": ("triton-wide", False, False), "F": ("triton-flash", False, False),
            "G": ("flashinfer", False, False), "V3-eager": ("triton-flash", False, False)}


def percentile(values, p=0.95):
    return sorted(values)[math.ceil(p * len(values)) - 1] if values else None


def workload(kind, count, interval, seed):
    rng = random.Random(seed)
    result = []
    for i in range(count):
        prompt, output = (128, 32)
        if kind == "short":
            prompt, output = (64, 16) if i % 2 == 0 else (128, 32)
        if kind == "mixed":
            prompt, output = (1024, 128) if i % 3 == 1 else (128, 16)
        result.append(dict(id=str(i), prompt=[rng.randrange(100, 9000) for _ in range(prompt)],
                           max_new=output, arrival_ms=i * interval))
    return result


def trial(dec, rows, policy, batch, max_len, static, fixed, eos=()):
    cap, size = dec.capacity, dec.page_size
    pool = PagePool(cap, size, max_len if fixed else None)
    gpu = dec.device.type == "cuda"
    # Load, tokenize and validate the input trace outside the timed interval.
    start = 0.
    s = Scheduler(dec, pool, batch, max_len, eos=eos, static=static,
                  clock=lambda: time.perf_counter() - start, trace=False)
    for item in rows:
        s.submit(Request(item["id"], tuple(item["prompt"]), item["max_new"], item["arrival_ms"]/1000))
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    error = None
    try:
        reqs = s.run()
    except Exception as exc:
        error = repr(exc)
        reqs = list(s.requests.values())
    end = time.perf_counter()-start if error else max(r.times[-1] for r in reqs)
    elapsed = end - min(r.arrival for r in reqs)
    ttft = [r.times[0] - r.arrival for r in reqs if r.times]
    tpot = [(r.times[-1] - r.times[0])/(len(r.times)-1) for r in reqs if len(r.times) > 1]
    itl = [b-a for r in reqs for a, b in zip(r.times, r.times[1:])]
    waits = [r.admitted-r.arrival for r in reqs if r.admitted is not None]
    return dict(policy=policy, seconds=elapsed, tokens_per_s=sum(len(r.output) for r in reqs)/max(1e-12,elapsed),
                completed=sum(r.status in ("length","eos") for r in reqs),
                failed=sum(r.status == "failed" for r in reqs), error=error,
                final_backlog=len(s.waiting), peak_ready_queue=s.peak_waiting,
                p95_ttft_ms=1000*percentile(ttft) if ttft else None, p95_tpot_ms=1000*percentile(tpot) if tpot else None,
                p95_itl_ms=1000*percentile(itl) if itl else None, p95_wait_ms=1000*percentile(waits) if waits else None,
                pool_bytes=cap*size*dec.bytes_per_token, peak_assigned_bytes=s.peak_pages*size*dec.bytes_per_token,
                peak_valid_bytes=s.peak_valid_tokens*dec.bytes_per_token, peak_promised_pages=s.peak_promised,
                slot_utilization=s.used_slot_samples/max(s.allocated_slot_samples, 1),
                peak_pool_occupancy=s.peak_pages/cap, free_at_end=pool.free_count,
                peak_cuda_bytes=torch.cuda.max_memory_allocated() if gpu else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if gpu else None,
                device_used_at_end_bytes=(torch.cuda.mem_get_info()[1]-torch.cuda.mem_get_info()[0]) if gpu else None,
                requests=[dict(id=r.id, tokens=r.output, times_s=r.times, admitted_s=r.admitted,
                               arrival_s=r.arrival, status=r.status) for r in reqs])


def environment(device, model=None):
    versions = {}
    for name in ("torch", "transformers", "triton", "triton-windows", "flashinfer-python"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    root = Path(__file__).resolve().parents[1]
    git_ref = None
    if (root/".git").exists():
        revision = subprocess.run(["git","-C",str(root),"rev-parse","HEAD"], capture_output=True,text=True)
        git_ref = revision.stdout.strip() if revision.returncode == 0 else None
    elif (root/"CODE_REVISION").exists():
        git_ref = (root/"CODE_REVISION").read_text().strip()
    driver = None
    if device.startswith("cuda"):
        try:
            query = subprocess.run(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                   capture_output=True,text=True,timeout=5)
            driver = query.stdout.strip() if query.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            pass
    cfg = model.config if model is not None else None
    return dict(model=getattr(cfg, "_name_or_path", None), model_dimensions=(dict(
                layers=cfg.num_hidden_layers,hq=cfg.num_attention_heads,hk=cfg.num_key_value_heads,
                dim=cfg.hidden_size//cfg.num_attention_heads) if cfg is not None else None),
                default_revision=REVISION if getattr(cfg, "_name_or_path", None)==MODEL_ID else None,
                code_revision=git_ref, driver=driver,
                python=platform.python_version(),
                torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if device.startswith("cuda") else None,
                versions=versions)


def main():
    p = argparse.ArgumentParser(description="A/B/C/D end-to-end arrival trace replay")
    p.add_argument("--model")
    p.add_argument("--device", default="cuda")
    p.add_argument("--policies", nargs="+", choices=POLICIES, default=["A", "B", "C", "D"])
    p.add_argument("--reference", action="store_true", help="use eager attention for A/B/C CPU smoke tests")
    p.add_argument("--workload", choices=["short", "mixed", "equal"], default="mixed")
    p.add_argument("--trace", type=Path, help="JSON array of id, prompt (token IDs), max_new, arrival_ms")
    p.add_argument("--requests", type=int, default=16)
    p.add_argument("--interval-ms", type=float, default=5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--cuda-graph", action="store_true", help="also enable graphs for explicitly selected eager controls")
    p.add_argument("--pool-gib", type=float, help="physical KV capacity in GiB, floored to a whole page")
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(a.rounds,a.requests,a.batch,a.max_length) < 1 or a.interval_ms < 0:
        p.error("invalid benchmark size")
    if a.reference and (a.cuda_graph or any(name not in ("A","B","C") for name in a.policies)):
        p.error("reference mode is available for policies A/B/C")
    torch.manual_seed(a.seed)
    model, _ = load(a.model, a.device)
    rows = json.loads(a.trace.read_text(encoding="utf8")) if a.trace else workload(a.workload, a.requests, a.interval_ms, a.seed)
    if not rows:
        p.error("trace is empty")
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/"trace.json").write_text(json.dumps(rows), encoding="utf8")
    records = []
    raw_path = a.output/"runs.jsonl"
    env = environment(a.device, model)
    env.update(source=a.model or MODEL_ID, dtype=str(model.dtype), seed=a.seed, batch=a.batch,
               max_length=a.max_length, rounds=a.rounds, fixed_output_lengths=True, pool_gib=a.pool_gib)
    (a.output/"environment.json").write_text(json.dumps(env, indent=2), encoding="utf8")
    with raw_path.open("w", encoding="utf8") as out:
        for policy in a.policies:
            backend, static, fixed = POLICIES[policy]
            backend = "reference" if a.reference else backend
            bytes_per_page = (2*model.config.num_hidden_layers*model.config.num_key_value_heads*
                              (model.config.hidden_size//model.config.num_attention_heads)*16*model.dtype.itemsize)
            capacity = int(a.pool_gib*2**30)//bytes_per_page if a.pool_gib is not None else a.batch*ceil_pages(a.max_length,16)
            if capacity < 1:
                p.error("KV pool must contain at least one page")
            graph = a.cuda_graph or policy in ("F","G")
            dec = Decoder(model, capacity, backend=backend, use_cuda_graph=graph, max_graph_batch=a.batch,
                          max_pages_per_req=ceil_pages(a.max_length,16))
            if a.pool_gib is not None:
                dec.k.zero_()
                dec.v.zero_()
            dec.warm_graphs()
            for i in range(a.rounds + 1):
                record = trial(dec, rows, policy, a.batch, a.max_length, static, fixed)
                if i or record["error"]:
                    record.update(round=i, backend=backend, cuda_graph=graph, logical_pool_pages=capacity)
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    records.append(record)
                    if record["error"]:
                        raise RuntimeError(f"replay failed; see {raw_path}: {record['error']}")
            del dec
    with (a.output/"summary.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "median_tokens_per_s", "min_tokens_per_s", "max_tokens_per_s",
                    "median_run_p95_ttft_ms", "median_run_p95_tpot_ms"])
        for policy in a.policies:
            group = [r for r in records if r["policy"] == policy]
            rates = [r["tokens_per_s"] for r in group]
            tpot = [r["p95_tpot_ms"] for r in group if r["p95_tpot_ms"] is not None]
            w.writerow([policy,statistics.median(rates),min(rates),max(rates),
                        statistics.median(r["p95_ttft_ms"] for r in group),statistics.median(tpot) if tpot else ""])
    print(a.output/"summary.csv")


if __name__ == "__main__":
    main()

