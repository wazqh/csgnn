from __future__ import annotations

from scripts.legacy_synthetic_parity import parity_rows


def test_exp_legacy_parity_smoke():
    rows = parity_rows("EXP", k=3, seed=0, epsilon=1e-5, limit_graphs=None, limit_pairs=1)
    assert rows
    assert all(row["run_status"] == "ok" for row in rows)
