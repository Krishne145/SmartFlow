"""Tests for automatic equation generation and AX = B matrix construction."""

import numpy as np

from src.equations import build_linear_system
from src.models import Junction, Road, TrafficNetwork


def test_build_linear_system_two_junctions():
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=150, outgoing=50),
            Junction("B", incoming=0, outgoing=100),
        ],
        roads=[
            Road("x1", "A", "B"),
        ],
    )

    system = build_linear_system(network)

    assert system.variable_names == ("x1",)
    assert system.junction_names == ("A", "B")
    np.testing.assert_allclose(system.A, np.array([[1.0], [-1.0]]))
    np.testing.assert_allclose(system.B, np.array([100.0, -100.0]))

    assert system.equations[0].balance_equation == "A: 150 = 50 + x1"
    assert system.equations[0].standard_equation == "x1 = 100"
    assert system.equations[1].balance_equation == "B: x1 = 100"
    assert system.equations[1].standard_equation == "-x1 = -100"


def test_build_linear_system_multi_junction_coefficients():
    # Junction B receives x1 from A and sends x2 to C.
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=200, outgoing=0),
            Junction("B", incoming=50, outgoing=80),
            Junction("C", incoming=0, outgoing=170),
        ],
        roads=[
            Road("x1", "A", "B"),
            Road("x2", "B", "C"),
        ],
    )

    system = build_linear_system(network)
    expected_A = np.array(
        [
            [1.0, 0.0],    # A: x1 = 200
            [-1.0, 1.0],   # B: -x1 + x2 = -30
            [0.0, -1.0],   # C: -x2 = -170
        ]
    )
    expected_B = np.array([200.0, -30.0, -170.0])

    np.testing.assert_allclose(system.A, expected_A)
    np.testing.assert_allclose(system.B, expected_B)
