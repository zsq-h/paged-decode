"""Open-loop rate sweep using the engine's own deterministic replay workload."""
import argparse
import gzip
import json
import statistics
from pathlib import Path

from bench.replay import environment, trial, workload
from engine.model import Decoder, load
from engine.pool import ceil_pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--workload", choices=["equal", "short", "mixed"], default="equal")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.batch < 1 or a.requests < max(4, 4*a.batch) or a.rounds < 1:
        parser.error("use at least four batches, four requests and one round")
    base = workload(a.workload, a.requests, 0, a.seed)
    max_len = 2048
    model, _ = load(a.model)
    cap = a.batch * ceil_pages(max_len, 16)
    dec = Decoder(model, cap, backend="triton")
    a.output.mkdir(parents=True, exist_ok=True)

    def run(rate):
        rows = [dict(row, arrival_ms=i*1000/rate if rate else 0.) for i, row in enumerate(base)]
        result = trial(dec, rows, "C", a.batch, max_len, False, False)
        if (result["error"] or result["completed"] != len(rows) or result["free_at_end"] != cap
                or any(len(r["tokens"]) != row["max_new"] for r, row in zip(result["requests"], rows))):
            raise RuntimeError(f"replay validation failed: {result['error']}")
        return result

    run(0)  # JIT, model and allocator warmup
    pilots = [run(0)["seconds"] for _ in range(3)]
    capacity = a.requests / statistics.median(pilots)
    factors = [0.55, 0.80, 0.95, 1.10, 1.35, 1.65]
    rates = [capacity*f for f in factors]
    config = dict(environment=environment("cuda"), seed=a.seed, workload=a.workload, model_path=a.model,
                  batch=a.batch, requests=a.requests, rounds=a.rounds, max_len=max_len, dtype=str(model.dtype),
                  pilot_seconds=pilots, burst_requests_per_s=capacity, offered_requests_per_s=rates,
                  overload_rule="median queue immediately before last arrival >= ceil(batch/2) and "
                                "median (last-quartile wait - first-quartile wait) >= one interarrival")
    (a.output/"config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    with gzip.open(a.output/"trace-base.json.gz", "wt", encoding="utf8") as f:
        json.dump(base, f)
    measurements = {r: [] for r in rates}
    with gzip.open(a.output/"runs.jsonl.gz", "wt", encoding="utf8") as raw:
        for rep in range(a.rounds):
            for rate in rates[rep % len(rates):] + rates[:rep % len(rates)]:
                rec = run(rate)
                reqs = sorted(rec["requests"], key=lambda r: r["arrival_s"])
                last = reqs[-1]["arrival_s"]
                queued = sum(r["admitted_s"] >= last for r in reqs[:-1])
                count = len(reqs)//4
                waits = [r["admitted_s"] - r["arrival_s"] for r in reqs]
                growth = statistics.median(waits[-count:]) - statistics.median(waits[:count])
                metrics = dict(queue_before_last=queued, wait_growth_ms=1000*growth,
                               p95_wait_ms=rec["p95_wait_ms"], tokens_per_s=rec["tokens_per_s"],
                               completed_per_s=len(reqs)/rec["seconds"], drain_s=rec["seconds"]-last,
                               completed=rec["completed"], failed=rec["failed"], final_backlog=rec["final_backlog"])
                measurements[rate].append(metrics)
                raw.write(json.dumps(dict(round=rep+1, offered=rate, **metrics, replay=rec))+"\n")
                raw.flush()
                print(f"round {rep+1} rate {rate:.2f} queue {queued}", flush=True)
    summary = []
    for rate, records in measurements.items():
        m = {k: statistics.median(r[k] for r in records) for k in records[0]}
        m["throughput_range"] = [min(r["tokens_per_s"] for r in records), max(r["tokens_per_s"] for r in records)]
        m["overload"] = m["queue_before_last"] >= (a.batch+1)//2 and m["wait_growth_ms"] >= 1000/rate
        summary.append(dict(offered=rate, **m))
    (a.output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
