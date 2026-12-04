import argparse
import csv
import json
from itertools import accumulate
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Plot median end-to-end throughput and run-to-run range")
    p.add_argument("directory", type=Path, help="output directory from bench.replay")
    a = p.parse_args()
    import matplotlib.pyplot as plt
    if (a.directory/"summary.json").is_file() and (a.directory/"config.json").is_file():
        points = json.loads((a.directory/"summary.json").read_text(encoding="utf8"))
        offered = [row["offered"] for row in points]
        fig, (rate, queue) = plt.subplots(2, 1, sharex=True, figsize=(6, 5), layout="constrained")
        rate.plot(offered, offered, linestyle=":", color="gray", label="Arrival rate")
        rate.plot(offered, [r["completed_per_s"] for r in points], "o-", color="#377b79", label="Completion rate")
        rate.set(ylabel="Requests / s", title="Open-loop replay")
        rate.legend()
        queue.plot(offered, [r["queue_before_last"] for r in points], "o-", color="#a2532e")
        queue.set(xlabel="Offered requests / s", ylabel="Waiting before last arrival")
        fig.savefig(a.directory/"saturation.png", dpi=160)
        plt.close(fig)
        return
    with (a.directory/"summary.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
    med = [float(r["median_tokens_per_s"]) for r in rows]
    errors = [[m-float(r["min_tokens_per_s"]) for m,r in zip(med,rows)],
              [float(r["max_tokens_per_s"])-m for m,r in zip(med,rows)]]
    ax.bar([r["policy"] for r in rows], med, color="#377b79", yerr=errors, capsize=4)
    ax.set(xlabel="Scheduling / attention policy", ylabel="Output tokens / second",
           title="End-to-end replay · median and observed range")
    fig.savefig(a.directory/"throughput.png", dpi=160)
    plt.close(fig)
    source = a.directory/"runs.jsonl"
    if source.is_file():
        from collections import Counter, defaultdict
        intervals = defaultdict(Counter)
        for line in source.read_text(encoding="utf8").splitlines():
            run = json.loads(line)
            for req in run["requests"]:
                times = req["times_s"]
                intervals[run["policy"]].update(round(1000*(b-a), 2) for a, b in zip(times, times[1:]))
        fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
        for policy, hist in sorted(intervals.items()):
            x = sorted(hist)
            if x:
                total = sum(hist.values())
                ax.step(x, [v/total for v in accumulate(hist[t] for t in x)], where="post", label=policy)
        if any(intervals.values()):
            ax.set(xscale="log", xlabel="Inter-token interval (ms, log scale)", ylabel="Cumulative fraction",
                   title="Observed inter-token intervals")
            ax.legend(title="Policy")
            fig.savefig(a.directory/"itl.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()

