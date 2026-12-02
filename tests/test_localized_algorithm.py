"""localized_algorithm: detect each lick by its depth relative to its own surroundings.

Instead of one session-wide amplitude threshold, every dip is measured against
the trace around it (window-limited prominence), so licks are found whether the
trace returns to the full baseline between licks or a paw on the sipper holds
it down (see tests/test_hierarchical_algorithm.py for that failure mode).
"""

import h5py
import numpy as np
import pytest

from data_analysis import localized_algorithm, filter_data  # noqa: F401
from tests.test_hierarchical_algorithm import _trace, _data, _dip, _hits, BASE, FS


@pytest.fixture
def h5f():
    f = h5py.File('mem', driver='core', backing_store=False, mode='w')
    yield f
    f.close()


def _run(h5f, tmp_path, data, name='m'):
    localized_algorithm({name: data}, h5f, str(tmp_path / 'log.txt'))
    return h5f[f'{name}/lick_indices'][()], h5f[f'{name}/lick_times'][()]


def test_detects_both_baseline_regimes(h5f, tmp_path):
    trace, a_idx, b_idx = _trace()
    idx, t = _run(h5f, tmp_path, _data(trace))
    assert _hits(idx, a_idx) == a_idx.size
    assert _hits(idx, b_idx) == b_idx.size
    assert idx.size == a_idx.size + b_idx.size
    assert np.all(np.diff(t) > 0)


def test_double_dip_within_one_lick_counts_once(h5f, tmp_path):
    """Two minima 20 ms apart (a notch in one contact) are one lick."""
    one = np.array([700, 600, 500, 560, 510, 600, 700])  # minima at samples 2 and 4
    parts = [np.full(100, BASE)]
    for _ in range(5):
        parts += [one, np.full(6, BASE)]
    parts.append(np.full(100, BASE))
    trace = np.concatenate(parts).astype(np.int64)
    idx, _ = _run(h5f, tmp_path, _data(trace))
    assert idx.size == 5


def test_sampling_gaps_do_not_suppress_licks(h5f, tmp_path):
    """Minimum lick separation is in seconds, not samples: a 100 ms sampling
    gap between two licks 120 ms apart must not merge them."""
    trace, a_idx, _ = _trace(n_b=0)
    times = np.arange(trace.size) / FS
    # Open a 90 ms hole in the samples between licks 10 and 11.
    gap_at = (a_idx[10] + a_idx[11]) // 2
    times[gap_at:] += 0.09
    data = _data(trace)
    data['time_data'] = times
    idx, _ = _run(h5f, tmp_path, data)
    assert _hits(idx, a_idx) == a_idx.size


def test_short_runs_are_rejected(h5f, tmp_path):
    """Licks come in rhythmic runs; a lone pair of dips is not kept."""
    parts = [np.full(300, BASE), _dip(BASE, 500), np.full(8, BASE), _dip(BASE, 500),
             np.full(300, BASE)]
    trace = np.concatenate(parts).astype(np.int64)
    idx, _ = _run(h5f, tmp_path, _data(trace))
    assert idx.size == 0


def test_long_contact_is_not_a_lick(h5f, tmp_path):
    """A dip that stays down far longer than a lick (paw resting) is rejected."""
    parts = [np.full(300, BASE), _dip(BASE, 500, n=4)[:5], np.full(60, 500),
             _dip(BASE, 500, n=4)[4:], np.full(300, BASE)]
    trace = np.concatenate(parts).astype(np.int64)
    idx, _ = _run(h5f, tmp_path, _data(trace))
    assert idx.size == 0


def test_flat_channel_saved_with_zero_licks(h5f, tmp_path):
    trace = np.full(5000, 600, dtype=np.int64)
    idx, t = _run(h5f, tmp_path, _data(trace), name='Control1')
    assert idx.size == 0 and t.size == 0


def test_registered_in_filter_data():
    import data_analysis
    import inspect
    src = inspect.getsource(data_analysis.filter_data)
    assert "'localized': localized_algorithm" in src
