"""hierarchical_algorithm must catch licks from two baseline regimes in one session.

Real case (ACG-26-5-3, 2026-11-02, ~21325 s): in some bouts the trace returns
to the ~810 baseline between licks (troughs ~470); in others a paw on the
sipper holds the trace near ~495 between licks (troughs ~380-445). No single
threshold detects both: a high threshold merges the paw-contact licks into one
over-long span, a low one never reaches the shallow troughs. basic_algorithm
keeps only the single best threshold, so it drops one whole regime.

The synthetic trace below reproduces that: regime A (returns to baseline) is
only detectable at thresholds above ~500, regime B (held-down baseline) only
below ~470, and B has one more lick so the basic argmax picks B and loses A.
"""

import h5py
import numpy as np
import pytest

from data_analysis import basic_algorithm, hierarchical_algorithm

FS = 100.0
BASE = 800


def _dip(top, bottom, n=4):
    """Linear ramp down from `top` to `bottom` and back up (2n+1 samples)."""
    down = np.linspace(top, bottom, n + 1)
    return np.r_[down, down[-2::-1]][1:-1].round().astype(int)


def _trace(n_a=30, n_b=31):
    rng = np.random.default_rng(1)
    # Slow sweep through every integer level: real traces visit every count, and
    # the depth rule counts discrete levels. It is one long span (never a lick).
    sweep = np.arange(BASE, 300, -1)
    parts = [np.full(200, BASE), sweep, sweep[::-1], np.full(200, BASE)]
    a_idx, b_idx = [], []
    # Regime A: each lick returns fully to baseline; trough 480.
    for _ in range(n_a):
        start = sum(p.size for p in parts)
        d = _dip(BASE, 480)
        a_idx.append(start + int(np.argmin(d)))
        parts += [d, np.full(5, BASE)]
    parts.append(np.full(300, BASE))
    # Regime B: drop to a held-down level of 470, lick to 380 from there.
    parts.append(_dip(BASE, 470, n=10)[:10])
    for _ in range(n_b):
        start = sum(p.size for p in parts)
        d = _dip(470, 380)
        b_idx.append(start + int(np.argmin(d)))
        parts += [d, np.full(4, 470)]
    parts.append(_dip(BASE, 470, n=10)[10:])
    parts.append(np.full(300, BASE))
    trace = np.concatenate(parts).astype(np.int64)
    trace = trace + rng.integers(-1, 2, size=trace.size) * (trace >= BASE - 1)
    return trace, np.array(a_idx), np.array(b_idx)


def _data(trace):
    n = trace.size
    return {'cap_data': trace, 'time_data': np.arange(n) / FS, 'fs': FS,
            'consumed_vol': 0.5, 'weight': 25.0,
            'used_start_idx': 0, 'used_stop_idx': n - 1}


@pytest.fixture
def h5f():
    f = h5py.File('mem', driver='core', backing_store=False, mode='w')
    yield f
    f.close()


def _hits(found, expected, tol=2):
    return sum(np.min(np.abs(found - e)) <= tol for e in expected) if found.size else 0


def test_basic_misses_one_regime(h5f, tmp_path):
    """Documents the failure mode the hierarchical algorithm fixes."""
    trace, a_idx, b_idx = _trace()
    basic_algorithm({'m': _data(trace)}, h5f, str(tmp_path / 'log.txt'))
    found = h5f['m/lick_indices'][()]
    assert _hits(found, b_idx) == b_idx.size
    assert _hits(found, a_idx) == 0


def test_hierarchical_detects_both_regimes(h5f, tmp_path):
    trace, a_idx, b_idx = _trace()
    hierarchical_algorithm({'m': _data(trace)}, h5f, str(tmp_path / 'log.txt'))
    found = h5f['m/lick_indices'][()]
    assert _hits(found, a_idx) == a_idx.size
    assert _hits(found, b_idx) == b_idx.size
    assert found.size == a_idx.size + b_idx.size  # no duplicates / extras
    assert np.all(np.diff(h5f['m/lick_times'][()]) > 0)


def test_hierarchical_equals_basic_with_single_regime(h5f, tmp_path):
    """With only one regime, every eligible threshold finds the same dips."""
    trace, a_idx, _ = _trace(n_b=0)
    basic_algorithm({'b': _data(trace)}, h5f, str(tmp_path / 'log.txt'))
    hierarchical_algorithm({'h': _data(trace)}, h5f, str(tmp_path / 'log.txt'))
    assert np.array_equal(h5f['b/lick_indices'][()], h5f['h/lick_indices'][()])
