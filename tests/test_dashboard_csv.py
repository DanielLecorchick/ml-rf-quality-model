"""Small unit checks for the dashboard CSV pilot without requiring the actual labeled CSV."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location(
    'benchmark_dashboard_csv', Path(__file__).resolve().parents[1] / 'scripts' / 'benchmark_dashboard_csv.py'
)
benchmark = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(benchmark)


def test_site_group_merges_multifrequency_nodes():
    assert benchmark.group_site('KD1LE node 43-1') == benchmark.group_site('KD1LE node 43-3')
    assert benchmark.group_site('AA6BD') != benchmark.group_site('WA9TKK')


def test_group_split_never_reuses_site():
    y = np.tile([0, 1], 12)
    groups = np.repeat([f'S{i}' for i in range(12)], 2)
    tr, va, te = benchmark.split_groups(y, groups, seed=42)
    assert set(groups[tr]).isdisjoint(groups[va])
    assert set(groups[tr]).isdisjoint(groups[te])
    assert set(groups[va]).isdisjoint(groups[te])
    assert all(set(y[i]) == {0, 1} for i in (tr, va, te))


def test_threshold_only_validation():
    y = np.array([0,0,1,1])
    score = np.array([.1,.2,.75,.85])
    th = benchmark.threshold_on_validation(y, score)
    assert benchmark.metrics(y,score,th)['f1_poor'] == 1.0
