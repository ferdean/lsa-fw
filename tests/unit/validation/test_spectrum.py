"""Tests for the window logic of the `spectrum` stage (scripts.campaign.cylinder)."""

from scripts.campaign.cylinder import (
    Disc,
    Eigenpair,
    covers_window,
    merge_window,
    searched_disc,
)


def _pair(value: complex, *, spurious: bool = False) -> Eigenpair:
    return Eigenpair(
        index=0,
        real=value.real,
        imag=value.imag,
        relative_error=0.0,
        dirichlet_share=0.0,
        spurious=spurious,
    )


def test_merge_window_keeps_each_physical_eigenvalue_once() -> None:
    pairs = [
        _pair(-0.04 + 0.02j),
        _pair(-0.04 + 0.02j - 1e-9),
        _pair(-0.04 - 0.02j),
        _pair(0.01 + 0.74j),
        _pair(-0.1 + 0.7j),
        _pair(-0.01 + 0.3j, spurious=True),
    ]
    merged = merge_window(pairs)
    assert [complex(p.real, p.imag) for p in merged] == [0.01 + 0.74j, -0.04 + 0.02j]


def test_searched_disc_reaches_the_farthest_eigenvalue() -> None:
    disc = searched_disc(0.5j, [_pair(-0.03 + 0.5j), _pair(0.9j)])
    assert disc == Disc(0.5j, 0.4)


def test_covers_window_detects_a_gap() -> None:
    discs = [Disc(shift, 0.16) for shift in (0.0, 0.25j, 0.5j, 0.75j)]
    assert covers_window(discs)
    assert not covers_window(discs[:2] + discs[3:])
