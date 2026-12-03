"""Tests for data models and invalid/missing input handling."""

import math
import pytest

from src.models import Junction, Road, TrafficNetwork, ValidationError


def test_valid_network_creation():
    j1 = Junction(" A ", incoming=100, outgoing=0)
    j2 = Junction("B", incoming=0, outgoing=100)
    r1 = Road(" x1 ", "A", "B")

    network = TrafficNetwork.create([j1, j2], [r1])
    assert network.junctions[0].name == "A"
    assert network.junctions[0].incoming == 100.0
    assert network.roads[0].name == "x1"


@pytest.mark.parametrize("bad_name", ["", "   ", None, 123])
def test_invalid_junction_name_raises(bad_name):
    with pytest.raises(ValidationError):
        Junction(bad_name, incoming=10, outgoing=0)


@pytest.mark.parametrize("bad_count", [-1, -0.01, None, True, "abc", math.nan, math.inf])
def test_invalid_junction_counts_raise(bad_count):
    with pytest.raises(ValidationError):
        Junction("A", incoming=bad_count, outgoing=0)
    with pytest.raises(ValidationError):
        Junction("A", incoming=0, outgoing=bad_count)


def test_self_loop_road_raises():
    with pytest.raises(ValidationError, match="same junction"):
        Road("x1", "A", "A")


def test_duplicate_junction_or_road_names_raise():
    j1 = Junction("A", 100, 0)
    j2 = Junction("B", 0, 100)
    r1 = Road("x1", "A", "B")
    r2 = Road("x1", "B", "A")

    with pytest.raises(ValidationError, match="Duplicate junction"):
        TrafficNetwork.create([j1, Junction("A", 0, 0)], [r1])

    with pytest.raises(ValidationError, match="Duplicate road"):
        TrafficNetwork.create([j1, j2], [r1, r2])


def test_unknown_junction_reference_raises():
    j1 = Junction("A", 100, 0)
    j2 = Junction("B", 0, 100)
    r_bad_start = Road("x1", "Z", "B")
    r_bad_end = Road("x2", "A", "Z")

    with pytest.raises(ValidationError, match="unknown start junction"):
        TrafficNetwork.create([j1, j2], [r_bad_start])

    with pytest.raises(ValidationError, match="unknown end junction"):
        TrafficNetwork.create([j1, j2], [r_bad_end])


def test_missing_junctions_or_roads_raises():
    with pytest.raises(ValidationError):
        TrafficNetwork.create([], [Road("x1", "A", "B")])

    with pytest.raises(ValidationError):
        TrafficNetwork.create([Junction("A", 0, 0)], [])
