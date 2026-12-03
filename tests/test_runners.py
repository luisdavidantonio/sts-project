import pytest

from src.runners import STAGES, resolve


def test_resolve_adds_dependencies_before_dependents():
    order = resolve(["calibration"])
    assert order == ["s3", "router", "calibration"]


def test_resolve_deduplicates_shared_dependencies():
    order = resolve(["s4", "router", "s3"])
    assert order == ["s3", "s4", "router"]


@pytest.mark.parametrize("name", list(STAGES))
def test_every_stage_resolves_with_known_dependencies(name):
    order = resolve([name])
    assert order[-1] == name
    for i, stage in enumerate(order):
        assert set(STAGES[stage].deps) <= set(order[:i])


def test_slides_runs_every_stage():
    assert set(resolve(["slides"])) == set(STAGES)
