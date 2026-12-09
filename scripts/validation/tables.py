"""Validation tables of Ch. 4: base-flow quantities, leading eigenvalues and the critical point against the literature.

Reads the outputs of `scripts.campaign.cylinder` and writes each table as CSV and as a LaTeX tabular. Run from the
repository root:

    python3 -m scripts.validation.tables --cases cases/cylinder --meshes geometry geometry_fine
"""

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pandas as pd

from scripts.validation.critical import cubic_critical_point, linear_critical_point

LITERATURE_CSV: Final[Path] = (
    Path(__file__).parents[1] / "figures" / "data" / "literature.csv"
)
BASELINE_JSON: Final[Path] = (
    Path(__file__).parents[2] / "tests" / "benchmark" / "cylinder_reference.json"
)
_EIGEN_RE: Final[tuple[float, ...]] = (40.0, 47.0, 60.0)
_LABELS: Final[dict[str, str]] = {
    "drag_x": r"$F_x$",
    "recirculation_length": r"$L_{\mathrm{recirc}}$",
    "re_c": r"$\mathrm{Re}_c$",
    "st_c": r"$\mathrm{St}_c$",
}


def load_literature(path: Path = LITERATURE_CSV) -> pd.DataFrame:
    """Read the literature reference values."""
    return pd.read_csv(path)


def baseflow_table(
    computed: dict[str, pd.DataFrame], literature: pd.DataFrame
) -> pd.DataFrame:
    """Compare F_x and L_recirc per mesh with every literature value at a swept Reynolds number."""
    refs = literature[literature["quantity"].isin(["drag_x", "recirculation_length"])]
    rows = []
    for mesh, df in computed.items():
        by_re = df.set_index("re")
        for ref in refs.itertuples(index=False):
            if ref.re not in by_re.index:
                continue
            value = float(by_re.at[ref.re, ref.quantity])
            rows.append(
                {
                    "mesh": mesh,
                    "quantity": ref.quantity,
                    "re": ref.re,
                    "computed": value,
                    "reference": ref.value,
                    "source": ref.source,
                    "relative_error": (value - ref.value) / ref.value,
                }
            )
    return pd.DataFrame(rows)


def eigenvalue_table(computed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """List the leading eigenvalue at the reference Reynolds numbers on every mesh, with the change to the first."""
    rows = []
    meshes = list(computed)
    for re in _EIGEN_RE:
        values = {}
        for mesh in meshes:
            df = computed[mesh].set_index("re")
            if re in df.index:
                values[mesh] = complex(df.at[re, "growth"], df.at[re, "omega"])
        if not values:
            continue
        first = values.get(meshes[0])
        for mesh, value in values.items():
            rows.append(
                {
                    "mesh": mesh,
                    "re": re,
                    "growth": value.real,
                    "omega": value.imag,
                    "strouhal": value.imag / math.tau,
                    "change_to_first_mesh": (
                        abs(value - first) if first is not None else math.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def critical_table(
    computed: dict[str, pd.DataFrame], literature: pd.DataFrame
) -> pd.DataFrame:
    """Critical Reynolds and Strouhal numbers per mesh (linear and cubic interpolation) and from the literature."""
    rows = []
    for mesh, df in computed.items():
        for point in (linear_critical_point(df), cubic_critical_point(df)):
            rows.append(
                {
                    "source": f"present, {mesh}, {point.method}",
                    "re_c": point.re_c,
                    "st_c": point.st_c,
                }
            )
    refs = literature[literature["quantity"].isin(["re_c", "st_c"])]
    for source, group in refs.groupby("source", sort=False):
        values = dict(zip(group["quantity"], group["value"]))
        rows.append(
            {
                "source": source,
                "re_c": values.get("re_c", math.nan),
                "st_c": values.get("st_c", math.nan),
            }
        )
    return pd.DataFrame(rows)


def baseline_table(
    baseflow: dict[str, pd.DataFrame],
    eigen: dict[str, pd.DataFrame],
    reference: dict,
) -> pd.DataFrame:
    """Differences to the values behind the August draft (`cylinder_reference.json`), to detect any drift."""
    rows = []
    sweep = baseflow.get("geometry")
    if sweep is not None:
        by_re = sweep.set_index("re")
        for re, values in reference["baseflow"].items():
            for quantity, ref in values.items():
                if float(re) in by_re.index:
                    value = float(by_re.at[float(re), quantity])
                    rows.append(
                        {
                            "quantity": f"{quantity} Re {re} (geometry)",
                            "difference": abs(value - ref) / abs(ref),
                            "kind": "relative",
                        }
                    )
    for mesh, values in reference["eigenvalue"].items():
        if mesh not in eigen:
            continue
        by_re = eigen[mesh].set_index("re")
        for re, (real, imag) in values.items():
            if float(re) in by_re.index:
                eigenvalue = complex(
                    by_re.at[float(re), "growth"], by_re.at[float(re), "omega"]
                )
                rows.append(
                    {
                        "quantity": f"eigenvalue Re {re} ({mesh})",
                        "difference": abs(eigenvalue - complex(real, imag)),
                        "kind": "absolute",
                    }
                )
    return pd.DataFrame(rows)


def to_latex(df: pd.DataFrame, formats: dict[str, str]) -> str:
    """Render a table as a booktabs tabular; columns not in `formats` are written as text."""
    header = " & ".join(_LABELS.get(c, c.replace("_", r"\_")) for c in df.columns)
    lines = [
        r"\begin{tabular}{" + "l" * len(df.columns) + "}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for row in df.itertuples(index=False):
        cells = [
            (
                format(value, formats[column]).replace("%", r"\%")
                if column in formats and not pd.isna(value)
                else str(value).replace("_", r"\_")
            )
            for column, value in zip(df.columns, row)
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _write(df: pd.DataFrame, path: Path, formats: dict[str, str]) -> None:
    df.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".tex").write_text(to_latex(df, formats), encoding="utf-8")
    print(f"{path.with_suffix('.csv')}\n{df.to_string(index=False)}\n")


def _read_per_mesh(
    cases: Path, meshes: Sequence[str], name: str
) -> dict[str, pd.DataFrame]:
    return {
        mesh: pd.read_csv(cases / mesh / name)
        for mesh in meshes
        if (cases / mesh / name).exists()
    }


def main() -> None:
    """Write the validation tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=Path("cases") / "cylinder")
    parser.add_argument("--meshes", nargs="+", default=["geometry", "geometry_fine"])
    args = parser.parse_args()

    out = args.cases / "validation"
    out.mkdir(parents=True, exist_ok=True)
    literature = load_literature()

    baseflow = _read_per_mesh(args.cases, args.meshes, "baseflow_quantities.csv")
    eigen = _read_per_mesh(args.cases, args.meshes, "leading_eigenvalues.csv")

    _write(
        baseflow_table(baseflow, literature),
        out / "baseflow_vs_literature",
        {"re": ".0f", "computed": ".4f", "reference": ".4f", "relative_error": "+.2%"},
    )
    _write(
        eigenvalue_table(eigen),
        out / "leading_eigenvalues",
        {
            "re": ".0f",
            "growth": ".5f",
            "omega": ".5f",
            "strouhal": ".5f",
            "change_to_first_mesh": ".1e",
        },
    )
    _write(
        critical_table(eigen, literature),
        out / "critical_point",
        {"re_c": ".2f", "st_c": ".4f"},
    )
    reference = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    _write(
        baseline_table(baseflow, eigen, reference),
        out / "difference_to_august",
        {"difference": ".2e"},
    )


if __name__ == "__main__":
    main()
