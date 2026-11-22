"""python -m sim  (or: shopper-sim)

  default   six-hour scenario with a 40-minute outage at the two-hour mark
  --quick   three-hour scenario, outage at the one-hour mark
  --sweep   two-hour steady state at several operating points (no outage)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .charts import bucket_mean, bucket_share, line_chart
from .report import SWEEP_COLUMNS, format_table, phase_table, write_timeseries
from .run import Result, Scenario, run_policy

POLICIES = ("ttl_30m", "ttl_180m", "shopper", "oracle")

SWEEP_POINTS = [
    ("ttl, soft x 2", "ttl_30m", dict(soft_scale=2.0)),
    ("shopper, target 0.2", "shopper", dict(target=0.2)),
    ("ttl, soft x 1", "ttl_30m", dict(soft_scale=1.0)),
    ("shopper, target 0.3", "shopper", dict(target=0.3)),
    ("oracle, target 0.3", "oracle", dict(target=0.3)),
    ("ttl, soft x 0.5", "ttl_30m", dict(soft_scale=0.5)),
    ("shopper, target 0.5", "shopper", dict(target=0.5)),
    ("ttl, soft x 0.25", "ttl_30m", dict(soft_scale=0.25)),
]


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def scenario_run(sc: Scenario, out: Path, policies: tuple[str, ...]) -> list[Result]:
    results = []
    for name in policies:
        log(f"running {name} ...")
        result = run_policy(name, sc, log=log)
        log(f"  done in {result.seconds:.0f}s")
        results.append(result)
    table = phase_table(results, sc.phases())
    header = "Six-hour run" if sc.duration >= 6 * 3600 else f"{sc.duration / 3600:.0f}-hour run"
    text = f"{header}: seed {sc.seed}, outage {sc.outage}\n\n{table}\n"
    (out / "full_results.txt").write_text(text)
    print(text)
    write_timeseries(out / "timeseries.csv", results)

    bucket = 10
    hours = f"x: {sc.duration / 3600:.0f} h"
    shade = sc.outage
    line_chart(out / "origin_rps.svg", "Origin requests per second (10 s mean)",
               {r.policy: bucket_mean(r.origin, bucket) for r in results},
               seconds_per_point=bucket, shade=shade, y_label=f"y: req/s; {hours}")
    line_chart(out / "stale_share.svg", "Share of responses carrying a stale (changed) value, %",
               {r.policy: bucket_share(r.wrong, r.correct, r.wrong, r.error, bucket=bucket) for r in results},
               seconds_per_point=bucket, shade=shade, y_label=f"y: %; {hours}")
    line_chart(out / "error_share.svg", "Share of requests answered with an error, %",
               {r.policy: bucket_share(r.error, r.correct, r.wrong, r.error, bucket=bucket) for r in results},
               seconds_per_point=bucket, shade=shade, y_label=f"y: %; {hours}")
    priced = [r for r in results if r.price is not None and r.policy == "shopper"]
    if priced:
        line_chart(out / "price.svg", "Shopper: shared origin price (refresh bought when P(changed) exceeds price x Exp(1))",
                   {r.policy: bucket_mean(r.price, bucket) for r in priced},
                   seconds_per_point=bucket, shade=shade, y_label="y: price (log); x: 6 h", log_y=True)
    return results


def sweep_run(sc: Scenario, out: Path) -> None:
    rows = []
    for label, name, kw in SWEEP_POINTS:
        log(f"sweep: {label} ...")
        result = run_policy(name, sc, **kw)
        row = result.phase_rows(sc.phases())[0]
        rows.append({"point": label, "wrong": row["wrong"], "error": row["error"], "origin_rps": row["origin_rps"]})
    table = format_table(rows, SWEEP_COLUMNS)
    text = f"Steady-state sweep ({sc.duration / 3600:.0f} h, no outage, seed {sc.seed})\n\n{table}\n"
    (out / "sweep_results.txt").write_text(text)
    print(text)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="shopper-sim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="three-hour run, outage at 1 h")
    ap.add_argument("--sweep", action="store_true", help="steady-state Pareto sweep instead of the outage scenario")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--policies", default=",".join(POLICIES))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.sweep:
        sweep_run(Scenario(duration=2 * 3600, outage=None, seed=args.seed), args.out)
        return
    if args.quick:
        sc = Scenario(duration=3 * 3600, outage=(3600, 3600 + 2400), seed=args.seed)
    else:
        sc = Scenario(seed=args.seed)
    scenario_run(sc, args.out, tuple(args.policies.split(",")))


if __name__ == "__main__":
    main()
