from __future__ import annotations

import pytest

from svzerodtrees.io.inflow_handler import Inflow


def test_periodic_reads_headerless_two_column_csv(tmp_path):
    inflow_csv = tmp_path / "inflow.csv"
    inflow_csv.write_text(
        "0.0,-1.0\n0.5,-2.0\n1.0,-3.0\n",
        encoding="utf-8",
    )

    inflow = Inflow.periodic(path=str(inflow_csv))

    assert inflow.t == pytest.approx([0.0, 0.5, 1.0])
    assert inflow.q == pytest.approx([-1.0, -2.0, -3.0])
    assert inflow.t_per == pytest.approx(1.0)
