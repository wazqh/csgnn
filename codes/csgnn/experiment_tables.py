from __future__ import annotations

from pathlib import Path

from .experiment_io import read_csv, write_csv


def export_csv_table(input_csv: str, output_csv: str) -> None:
    rows = read_csv(input_csv)
    fieldnames = list(rows[0]) if rows else []
    write_csv(output_csv, fieldnames, rows)


def export_latex_table(input_csv: str, output_tex: str) -> None:
    rows = read_csv(input_csv)
    path = Path(output_tex)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    headers = list(rows[0])
    lines = ["\\begin{tabular}{" + "l" * len(headers) + "}", " \\hline", " & ".join(headers) + " \\\\", " \\hline"]
    for row in rows:
        lines.append(" & ".join(str(row.get(header, "")) for header in headers) + " \\\\")
    lines.extend([" \\hline", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
