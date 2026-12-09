"""Tests for the Ch. 4 validation post-processing (scripts.validation)."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from scripts.validation.critical import cubic_critical_point, linear_critical_point
from scripts.validation.tables import (
    BASELINE_JSON,
    baseline_table,
    baseflow_table,
    critical_table,
    eigenvalue_table,
    load_literature,
    to_latex,
)


def _sweep(re: np.ndarray, re_c: float = 46.8) -> pd.DataFrame:
    return pd.DataFrame(
        {"re": re, "growth": 0.004 * (re - re_c), "omega": 0.7 + 0.001 * re}
    )


def test_linear_critical_point_is_exact_for_linear_growth() -> None:
    point = linear_critical_point(_sweep(np.arange(40.0, 91.0, 5.0)))
    assert point.re_c == pytest.approx(46.8)
    assert point.st_c == pytest.approx((0.7 + 0.001 * 46.8) / math.tau)
    assert (point.re_lo, point.re_hi) == (45.0, 50.0)


def test_cubic_critical_point_recovers_cubic_growth() -> None:
    re = np.arange(40.0, 91.0, 5.0)
    df = pd.DataFrame(
        {
            "re": re,
            "growth": 1e-5 * (re - 46.8) * (re + 10.0) ** 2,
            "omega": 0.7 + 0 * re,
        }
    )
    assert cubic_critical_point(df).re_c == pytest.approx(46.8, abs=1e-10)
    assert linear_critical_point(df).re_c != pytest.approx(46.8, abs=1e-3)


def test_critical_point_ignores_row_order_and_duplicates() -> None:
    df = _sweep(np.array([50.0, 40.0, 45.0, 47.0, 45.0, 60.0]))
    assert linear_critical_point(df).re_c == pytest.approx(46.8)


def test_critical_point_rejects_sweep_without_crossing() -> None:
    with pytest.raises(ValueError, match="sign change"):
        linear_critical_point(_sweep(np.arange(50.0, 60.0)))


def test_literature_values_are_complete() -> None:
    literature = load_literature()
    assert set(literature["quantity"]) == {
        "drag_x",
        "recirculation_length",
        "re_c",
        "st_c",
    }
    assert literature["source"].notna().all()
    assert literature["checked_via"].str.match("^(primary|secondary): ").all()


def test_baseflow_table_relative_error() -> None:
    computed = {
        "coarse": pd.DataFrame(
            {
                "re": [20.0, 40.0],
                "drag_x": [1.0, 0.75],
                "recirculation_length": [1.4, 2.7],
            }
        )
    }
    literature = pd.DataFrame(
        {
            "quantity": ["drag_x", "drag_x"],
            "re": [40.0, 30.0],
            "value": [0.74655, 0.86],
            "source": ["Gautier et al. 2013", "unswept"],
        }
    )
    table = baseflow_table(computed, literature)
    assert len(table) == 1
    assert table.loc[0, "relative_error"] == pytest.approx((0.75 - 0.74655) / 0.74655)


def test_eigenvalue_and_critical_tables() -> None:
    re = np.array([40.0, 45.0, 46.0, 47.0, 48.0, 50.0, 60.0])
    computed = {"coarse": _sweep(re), "fine": _sweep(re, re_c=46.9)}
    eig = eigenvalue_table(computed)
    assert set(eig["re"]) == {40.0, 47.0, 60.0}
    fine_40 = eig[(eig["mesh"] == "fine") & (eig["re"] == 40.0)].iloc[0]
    assert fine_40["change_to_first_mesh"] == pytest.approx(0.004 * 0.1)

    crit = critical_table(computed, load_literature())
    present = crit[crit["source"].str.startswith("present")]
    assert len(present) == 4
    assert present["re_c"].iloc[0] == pytest.approx(46.8)


def test_to_latex_escapes_text_and_percent() -> None:
    df = pd.DataFrame({"mesh": ["geometry_fine"], "relative_error": [0.0123]})
    latex = to_latex(df, {"relative_error": "+.2%"})
    assert r"geometry\_fine & +1.23\% \\" in latex


def test_baseline_table_against_reference_json() -> None:
    reference = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    ref_40 = reference["baseflow"]["40"]
    baseflow = {
        "geometry": pd.DataFrame(
            {
                "re": [40.0],
                "drag_x": [ref_40["drag_x"]],
                "recirculation_length": [ref_40["recirculation_length"] * 1.01],
            }
        )
    }
    real, imag = reference["eigenvalue"]["geometry_fine"]["60"]
    eigen = {
        "geometry_fine": pd.DataFrame(
            {"re": [60.0], "growth": [real + 1e-6], "omega": [imag]}
        )
    }
    table = baseline_table(baseflow, eigen, reference).set_index("quantity")
    assert table.at["drag_x Re 40 (geometry)", "difference"] == 0.0
    assert table.at[
        "recirculation_length Re 40 (geometry)", "difference"
    ] == pytest.approx(0.01)
    assert table.at["eigenvalue Re 60 (geometry_fine)", "difference"] == pytest.approx(
        1e-6
    )
