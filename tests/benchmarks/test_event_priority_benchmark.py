"""장치·DB 호출 없이 우선순위 계산의 비교 기준을 기록한다."""

import pytest

from src.event_priority import event_priority

pytest.importorskip("pytest_benchmark")


def test_priority_calculation(benchmark):
    result = benchmark.pedantic(
        event_priority,
        args=({"type": "zone_dwelling", "severity": "critical"},),
        iterations=100,
        rounds=10,
    )
    assert result == 3
