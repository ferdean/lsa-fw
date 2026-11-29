"""Collect the eigenvalues written by `.examples/eigenvalues.py` into `sigma_vs_re.csv`."""

import math
from pathlib import Path
from typing import Final

import pandas as pd

_CASES_DIR: Final[Path] = Path(__file__).parents[2] / "cases" / "cylinder"
_CSV_OUT: Final[Path] = _CASES_DIR / "sigma_vs_re.csv"


def _read_sigma(case_dir: Path) -> dict[str, float] | None:
    try:
        re_val = float(case_dir.name.split("_", 1)[1])
    except ValueError:
        return None

    sigma_path = case_dir / "sigma_eig0.txt"
    if not sigma_path.exists():
        return None

    real_str, imag_str = sigma_path.read_text(encoding="utf-8").split()[:2]
    return {
        "re": re_val,
        "growth": float(real_str),
        "strouhal": float(imag_str) / math.tau,
    }


def main() -> None:
    """Write growth rate and Strouhal number of every `reynolds_<Re>` case to CSV."""
    rows = [
        row
        for case_dir in sorted(_CASES_DIR.glob("reynolds_*"))
        if (row := _read_sigma(case_dir)) is not None
    ]
    if not rows:
        raise SystemExit(f"No sigma files found under {_CASES_DIR}")

    df = pd.DataFrame(rows).sort_values("re").reset_index(drop=True)
    df.to_csv(_CSV_OUT, index=False)
    print(f"Wrote data: {_CSV_OUT}")


if __name__ == "__main__":
    main()
