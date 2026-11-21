"""Text tables and CSV output."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .run import Result


def format_table(rows: list[dict], columns: list[tuple[str, str, str]]) -> str:
    """Columns are (key, header, format). A repeated first column is blanked."""
    cells = [[r[k] if isinstance(r[k], str) else format(r[k], f) for k, _, f in columns] for r in rows]
    widths = [max(len(header), *(len(c[i]) for c in cells)) for i, (_, header, _) in enumerate(columns)]
    lines = ["  ".join(header.ljust(w) for (_, header, _), w in zip(columns, widths))]
    lines.append("  ".join("-" * w for w in widths))
    previous = None
    for cell_row in cells:
        shown = list(cell_row)
        if shown[0] == previous:
            shown[0] = ""
        previous = cell_row[0]
        lines.append("  ".join(s.ljust(w) for s, w in zip(shown, widths)))
    return "\n".join(lines)


PHASE_COLUMNS = [
    ("phase", "Phase", ""),
    ("policy", "Policy", ""),
    ("correct", "correct %", ".1f"),
    ("wrong", "wrong %", ".1f"),
    ("error", "error %", ".1f"),
    ("origin_rps", "origin req/s", ".1f"),
    ("peak_rps", "peak req/s", ".0f"),
]

SWEEP_COLUMNS = [
    ("point", "Operating point", ""),
    ("wrong", "wrong %", ".1f"),
    ("error", "error %", ".1f"),
    ("origin_rps", "origin req/s", ".1f"),
]


def phase_table(results: list[Result], phases) -> str:
    rows = []
    for name, a, b in phases:
        for r in results:
            rows.extend(r.phase_rows([(name, a, b)]))
    return format_table(rows, PHASE_COLUMNS)


def write_timeseries(path: Path, results: list[Result], bucket: int = 10) -> None:
    n = len(results[0].t) // bucket
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        header = ["t"]
        for r in results:
            header += [f"{r.policy}_correct", f"{r.policy}_wrong", f"{r.policy}_error", f"{r.policy}_origin_rps"]
            if r.price is not None:
                header.append(f"{r.policy}_price")
        writer.writerow(header)
        for i in range(n):
            sl = slice(i * bucket, (i + 1) * bucket)
            row = [i * bucket]
            for r in results:
                tot = max(r.correct[sl].sum() + r.wrong[sl].sum() + r.error[sl].sum(), 1)
                row += [f"{100 * r.correct[sl].sum() / tot:.2f}", f"{100 * r.wrong[sl].sum() / tot:.2f}",
                        f"{100 * r.error[sl].sum() / tot:.2f}", f"{r.origin[sl].mean():.2f}"]
                if r.price is not None:
                    row.append(f"{np.exp(np.log(r.price[sl]).mean()):.4g}")
            writer.writerow(row)
