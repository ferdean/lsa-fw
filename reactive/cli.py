"""LSA-FW reactive CLI.

Subcommands:
- ``sweep``: steady state and leading eigenvalues of the cavity for every (fk, ra) pair of the given lists, written to a
  CSV file with the free-slip reference of `reactive.reference` where it applies.
- ``neutral``: Rayleigh number at which the leading real eigenvalue crosses zero, by the secant method, for each fk.

Example usage (verification, free-slip side walls):

    python -m reactive sweep --fk 0.2 0.4 0.6 0.8 0.85 --ra 0 --side-walls free_slip --out out/reactive/fk_sweep.csv
    python -m reactive neutral --fk 0.2 0.4 0.6 0.8 --ra-guess 2000 --side-walls free_slip \
        --out out/reactive/neutral.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
from pathlib import Path

from mpi4py import MPI

from lib.loggingutils import log_global, setup_logging

from . import reference
from .bcs import WallSlip
from .cavity import (
    Cavity,
    CavityConfig,
    EigenResult,
    build_cavity,
    leading_eigenvalues,
    solve_steady_state,
    vortex_seed,
)
from .operators import ReactiveParameters

logger = logging.getLogger(__name__)


def _cavity_config(args: argparse.Namespace) -> CavityConfig:
    return CavityConfig(
        cells=args.cells,
        width=args.width,
        side_walls=args.side_walls,
        horizontal_walls=args.horizontal_walls,
    )


def _evaluate(
    cavity: Cavity, params: ReactiveParameters, args: argparse.Namespace
) -> EigenResult:
    seed = vortex_seed(cavity.spaces, args.width, args.seed) if args.seed else None
    state = solve_steady_state(cavity, params, steps=args.steps, initial_guess=seed)
    return leading_eigenvalues(
        cavity, state, params, num=args.num_eig, target=args.target
    )


def _reference(
    params: ReactiveParameters, args: argparse.Namespace, num: int
) -> list[complex]:
    if args.side_walls is not WallSlip.FREE_SLIP or args.seed:
        return []
    stress_free = args.horizontal_walls is WallSlip.FREE_SLIP
    spectrum = reference.box_spectrum(
        params.fk,
        params.ra,
        params.pr,
        width=args.width,
        num=num,
        stress_free=stress_free,
    )
    return list(spectrum)


def _write_rows(path: Path, header: list[str], rows: list[list[float]]) -> None:
    if MPI.COMM_WORLD.rank != 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    log_global(logger, logging.INFO, "Wrote '%s'.", path)


def _sweep(args: argparse.Namespace) -> None:
    cavity = build_cavity(_cavity_config(args))
    num = args.num_eig
    header = ["fk", "ra", "pr", "theta_max", "velocity_max"]
    header += [f"{part}_{i}" for i in range(num) for part in ("re", "im")]
    header += [f"ref_{part}_{i}" for i in range(num) for part in ("re", "im")]
    rows = []
    for fk in args.fk:
        for ra in args.ra:
            params = ReactiveParameters(fk=fk, ra=ra, pr=args.pr)
            result = _evaluate(cavity, params, args)
            sigma = list(result.sigma[:num]) + [complex("nan")] * (
                num - len(result.sigma[:num])
            )
            ref = _reference(params, args, num) or [complex("nan")] * num
            rows.append(
                [fk, ra, args.pr, result.theta_max, result.velocity_max]
                + [x for s in sigma for x in (s.real, s.imag)]
                + [x for s in ref for x in (s.real, s.imag)]
            )
            log_global(
                logger,
                logging.INFO,
                "fk = %.4f, ra = %.2f: sigma_0 = %s",
                fk,
                ra,
                sigma[0],
            )
    _write_rows(args.out, header, rows)


def _neutral(args: argparse.Namespace) -> None:
    cavity = build_cavity(_cavity_config(args))
    rows = []
    for fk in args.fk:

        def growth(ra: float) -> float:
            result = _evaluate(
                cavity, ReactiveParameters(fk=fk, ra=ra, pr=args.pr), args
            )
            return float(result.sigma[0].real)

        ra0, ra1 = args.ra_guess, 1.1 * args.ra_guess
        g0, g1 = growth(ra0), growth(ra1)
        for _ in range(args.max_it):
            ra0, ra1, g0 = ra1, ra1 - g1 * (ra1 - ra0) / (g1 - g0), g1
            g1 = growth(ra1)
            if abs(g1) < args.tol:
                break
        ref = [float("nan")] * 2
        if args.side_walls is WallSlip.FREE_SLIP:
            stress_free = args.horizontal_walls is WallSlip.FREE_SLIP
            ref = [
                reference.critical_rayleigh(
                    fk, j * math.pi / args.width, pr=args.pr, stress_free=stress_free
                )
                for j in (1, 2)
            ]
        rows.append([fk, args.pr, ra1, g1, *ref])
        log_global(
            logger,
            logging.INFO,
            "fk = %.4f: ra_c = %.4f (residual growth %.2e)",
            fk,
            ra1,
            g1,
        )
    _write_rows(
        args.out, ["fk", "pr", "ra_c", "growth", "ref_ra_c_n1", "ref_ra_c_n2"], rows
    )


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--fk",
        type=float,
        nargs="+",
        required=True,
        help="Frank-Kamenetskii parameters",
    )
    parser.add_argument("--pr", type=float, default=1.0, help="Prandtl number")
    parser.add_argument("--cells", type=int, default=32, help="Cells per unit length")
    parser.add_argument(
        "--width", type=float, default=2.0, help="Cavity width (height is 2)"
    )
    parser.add_argument(
        "--side-walls", type=WallSlip, choices=list(WallSlip), default=WallSlip.NO_SLIP
    )
    parser.add_argument(
        "--horizontal-walls",
        type=WallSlip,
        choices=list(WallSlip),
        default=WallSlip.NO_SLIP,
    )
    parser.add_argument("--steps", type=int, default=4, help="Continuation steps in fk")
    parser.add_argument(
        "--seed", type=float, default=0.0, help="Vortex amplitude of the initial guess"
    )
    parser.add_argument("--num-eig", type=int, default=6, help="Number of eigenvalues")
    parser.add_argument("--target", type=float, default=0.5, help="Shift-invert target")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV file")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LSA-FW reactive cavity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose logging"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sweep = subparsers.add_parser("sweep", help="Leading eigenvalues over (fk, ra)")
    _common(sweep)
    sweep.add_argument(
        "--ra", type=float, nargs="+", default=[0.0], help="Rayleigh numbers"
    )
    sweep.set_defaults(func=_sweep)

    neutral = subparsers.add_parser(
        "neutral", help="Critical Rayleigh number for each fk"
    )
    _common(neutral)
    neutral.add_argument(
        "--ra-guess", type=float, required=True, help="First secant guess"
    )
    neutral.add_argument(
        "--tol", type=float, default=1e-8, help="Tolerance on the leading growth rate"
    )
    neutral.add_argument(
        "--max-it", type=int, default=20, help="Maximum secant iterations"
    )
    neutral.set_defaults(func=_neutral)

    args = parser.parse_args()
    setup_logging(verbose=args.verbose)
    args.func(args)
