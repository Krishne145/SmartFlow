"""Tests for solving AX = B, solution classification, nonnegativity, and verification."""

import math
import numpy as np
import pytest

from src.models import Junction, Road, TrafficNetwork, ValidationError
from src.solver import SolutionType, solve_traffic_network


def test_unique_valid_solution():
    # A -(x1)-> B -(x2)-> C
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=150, outgoing=50),
            Junction("B", incoming=20, outgoing=40),
            Junction("C", incoming=0, outgoing=80),
        ],
        roads=[
            Road("x1", "A", "B"),
            Road("x2", "B", "C"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.UNIQUE
    assert result.is_physically_valid is True
    assert result.negative_flows == ()
    assert result.all_verified is True
    assert result.max_residual < 1e-9
    assert result.flows == pytest.approx({"x1": 100.0, "x2": 80.0})


def test_unique_solution_with_negative_flow_flagged_invalid():
    # A has 50 entering, 100 leaving => x1 (A -> B) must be -50.
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=50, outgoing=100),
            Junction("B", incoming=50, outgoing=0),
        ],
        roads=[
            Road("x1", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.UNIQUE
    assert result.flows == pytest.approx({"x1": -50.0})
    assert result.is_physically_valid is False
    assert result.negative_flows == ("x1",)
    assert result.all_verified is True  # Algebraically balances, though physically invalid.


def test_inconsistent_system_no_solution():
    # Total incoming (100) != Total outgoing (50) => impossible to balance.
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=100, outgoing=0),
            Junction("B", incoming=0, outgoing=50),
        ],
        roads=[
            Road("x1", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.NO_SOLUTION
    assert result.flows is None
    assert result.is_physically_valid is False
    assert result.all_verified is False
    assert result.rank_A < result.rank_augmented


def test_multiple_solutions_four_junction_loop_finds_valid_nonnegative_flow():
    # Classic 4-junction loop:
    # A -> B (x1), B -> C (x2), D -> C (x3), A -> D (x4)
    # With x4 = t: x1 = 400 - t, x2 = 300 - t, x3 = 200 + t => valid for 0 <= t <= 300.
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=400, outgoing=0),
            Junction("B", incoming=200, outgoing=300),
            Junction("C", incoming=0, outgoing=500),
            Junction("D", incoming=200, outgoing=0),
        ],
        roads=[
            Road("x1", "A", "B"),
            Road("x2", "B", "C"),
            Road("x3", "D", "C"),
            Road("x4", "A", "D"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.MULTIPLE_SOLUTIONS
    assert result.rank_A == result.rank_augmented == 3
    assert result.num_unknowns == 4
    assert result.free_variables == ("x4",)
    assert result.free_variable_bounds is not None
    assert result.free_variable_bounds.variable_name == "x4"
    assert math.isclose(result.free_variable_bounds.min_value, 0.0, abs_tol=1e-9)
    assert math.isclose(result.free_variable_bounds.max_value, 300.0, abs_tol=1e-9)

    assert result.is_physically_valid is True
    assert result.flows is not None
    assert all(val >= 0.0 for val in result.flows.values())
    assert result.all_verified is True

    # Double check directly against matrix AX = B.
    x_vec = np.array([result.flows[name] for name in result.system.variable_names])
    np.testing.assert_allclose(result.system.A @ x_vec, result.system.B, atol=1e-7)


def test_multiple_solutions_where_lstsq_is_negative_but_nonnegative_exists():
    # A has 0 in, 50 out; B has 50 in, 0 out.
    # Two roads: x1: A -> B? Wait: if x1: B -> A and x2: A -> B:
    # At A: x1 - x2 = 50 (since 0 + x1 = 50 + x2).
    # lstsq returns x1 = 25, x2 = -25 (negative!), whereas (x1=50, x2=0) is valid >= 0!
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=0, outgoing=50),
            Junction("B", incoming=50, outgoing=0),
        ],
        roads=[
            Road("x1", "B", "A"),
            Road("x2", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.MULTIPLE_SOLUTIONS
    assert result.is_physically_valid is True
    assert result.flows is not None
    assert all(v >= 0.0 for v in result.flows.values())
    assert result.flows["x1"] - result.flows["x2"] == 50.0
    assert result.all_verified is True


def test_multiple_solutions_with_no_nonnegative_solution():
    # Two parallel roads x1, x2 from A to B, but A has 0 in and 100 out => x1 + x2 = -100.
    # Mathematically underdetermined (infinitely many solutions), but none can have x1, x2 >= 0!
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=0, outgoing=100),
            Junction("B", incoming=100, outgoing=0),
        ],
        roads=[
            Road("x1", "A", "B"),
            Road("x2", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.MULTIPLE_SOLUTIONS
    assert result.is_physically_valid is False
    assert result.flows is None
    assert result.all_verified is False


def test_isolated_inconsistent_junction_detected():
    # Junction C has no connected roads and unequal in/out counts.
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=100, outgoing=0),
            Junction("B", incoming=0, outgoing=100),
            Junction("C", incoming=25, outgoing=10),
        ],
        roads=[
            Road("x1", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.NO_SOLUTION
    assert result.is_physically_valid is False


def test_solver_uses_incoming_minus_outgoing_balance_convention():
    # Road x1 leaves A (+1) and enters B (-1).
    # At A: incoming(150) - outgoing(50) = 100 => +x1 = 100
    # At B: incoming(0) - outgoing(100) = -100 => -x1 = -100
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=150, outgoing=50),
            Junction("B", incoming=0, outgoing=100),
        ],
        roads=[
            Road("x1", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    np.testing.assert_allclose(result.system.A, np.array([[1.0], [-1.0]]))
    np.testing.assert_allclose(result.system.B, np.array([100.0, -100.0]))
    assert result.system.equations[0].standard_equation == "x1 = 100"
    assert result.system.equations[1].standard_equation == "-x1 = -100"
    assert result.flows == pytest.approx({"x1": 100.0})


def test_case_1_unique_solution_x_equals_15():
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=15, outgoing=0),
            Junction("B", incoming=0, outgoing=15),
        ],
        roads=[
            Road("x", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.UNIQUE
    assert result.flows == pytest.approx({"x": 15.0})
    assert result.is_physically_valid is True
    assert result.all_verified is True


def test_case_2_no_solution_x_equals_20_and_10():
    # At A: x = 20; at B: -x = -10 (i.e. x = 10) => inconsistent.
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=20, outgoing=0),
            Junction("B", incoming=0, outgoing=10),
        ],
        roads=[
            Road("x", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.NO_SOLUTION
    assert result.rank_A != result.rank_augmented
    assert result.flows is None
    assert result.is_physically_valid is False


def test_case_3_multiple_solutions_x_plus_y_equals_20():
    # Two parallel roads x, y from A to B => x + y = 20.
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=20, outgoing=0),
            Junction("B", incoming=0, outgoing=20),
        ],
        roads=[
            Road("x", "A", "B"),
            Road("y", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.MULTIPLE_SOLUTIONS
    assert result.rank_A == result.rank_augmented == 1
    assert result.num_unknowns == 2
    assert result.is_physically_valid is True
    assert result.flows is not None
    assert result.flows["x"] >= 0.0
    assert result.flows["y"] >= 0.0
    assert result.flows["x"] + result.flows["y"] == pytest.approx(20.0)
    assert result.all_verified is True


def test_case_4_no_physically_valid_nonnegative_solution_x_equals_minus_5():
    # At A: incoming(0) - outgoing(5) = -5 => x = -5.
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=0, outgoing=5),
            Junction("B", incoming=5, outgoing=0),
        ],
        roads=[
            Road("x", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.UNIQUE
    assert result.flows == pytest.approx({"x": -5.0})
    assert result.is_physically_valid is False
    assert result.negative_flows == ("x",)


def test_case_5_invalid_junction_references():
    j1 = Junction("A", incoming=10, outgoing=0)
    j2 = Junction("B", incoming=0, outgoing=10)

    with pytest.raises(ValidationError, match="unknown start junction"):
        TrafficNetwork.create([j1, j2], [Road("x", "MissingStart", "B")])

    with pytest.raises(ValidationError, match="unknown end junction"):
        TrafficNetwork.create([j1, j2], [Road("x", "A", "MissingEnd")])


def test_case_6_negative_known_traffic_counts():
    with pytest.raises(ValidationError, match="cannot be negative"):
        Junction("A", incoming=-10, outgoing=0)

    with pytest.raises(ValidationError, match="cannot be negative"):
        Junction("B", incoming=0, outgoing=-5)


def test_case_7_zero_traffic():
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=0, outgoing=0),
            Junction("B", incoming=0, outgoing=0),
        ],
        roads=[
            Road("x", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.UNIQUE
    assert result.flows == pytest.approx({"x": 0.0})
    assert result.is_physically_valid is True
    assert result.all_verified is True


def test_case_8_empty_inputs():
    with pytest.raises(ValidationError):
        TrafficNetwork.create([], [])

    with pytest.raises(ValidationError):
        TrafficNetwork.create([], [Road("x", "A", "B")])

    with pytest.raises(ValidationError):
        TrafficNetwork.create([Junction("A", 0, 0)], [])

    with pytest.raises(ValidationError):
        TrafficNetwork.create(None, None)

    with pytest.raises(ValidationError):
        Junction("", incoming=0, outgoing=0)

    with pytest.raises(ValidationError):
        Road("", "A", "B")


def test_audit_inconsistent_system_explains_contradiction():
    # A says x = 20, B says -x = -10 => total entering (20) != total leaving (10).
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=20, outgoing=0),
            Junction("B", incoming=0, outgoing=10),
        ],
        roads=[
            Road("x", "A", "B"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.NO_SOLUTION
    assert len(result.contradiction_details) >= 2
    combined_msg = " ".join(result.contradiction_details)
    assert "20" in combined_msg and "10" in combined_msg
    assert "A" in combined_msg and "B" in combined_msg
    assert "0 = 10" in combined_msg or "0 = -10" in combined_msg


def test_audit_disconnected_contradiction_detected_when_network_totals_match():
    # Component 1: A -> B (x1), A has in=20, B has out=10 (+10 excess)
    # Component 2: C -> D (x2), C has in=10, D has out=20 (-10 deficit)
    # Total incoming (30) == Total outgoing (30), yet equations STILL contradict!
    network = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=20, outgoing=0),
            Junction("B", incoming=0, outgoing=10),
            Junction("C", incoming=10, outgoing=0),
            Junction("D", incoming=0, outgoing=20),
        ],
        roads=[
            Road("x1", "A", "B"),
            Road("x2", "C", "D"),
        ],
    )

    result = solve_traffic_network(network)

    assert result.solution_type == SolutionType.NO_SOLUTION
    assert len(result.contradiction_details) >= 2
    assert any("Contradiction from" in d for d in result.contradiction_details)


def test_audit_verification_details_for_unique_and_multiple_solutions():
    # Unique solution verification check
    unique_net = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=30, outgoing=5),
            Junction("B", incoming=10, outgoing=35),
        ],
        roads=[Road("x", "A", "B")],
    )
    unique_res = solve_traffic_network(unique_net)
    assert unique_res.all_verified is True
    assert len(unique_res.verifications) == 2
    assert unique_res.verifications[0].total_entering == pytest.approx(30.0)
    assert unique_res.verifications[0].total_leaving == pytest.approx(30.0)
    assert unique_res.verifications[1].total_entering == pytest.approx(35.0)
    assert unique_res.verifications[1].total_leaving == pytest.approx(35.0)
    assert all(v.is_balanced for v in unique_res.verifications)

    # Multiple solutions verification check (2 free variables: x1, x2, x3)
    # A -(x1)-> B, A -(x2)-> B, B -(x3)-> A; A has in=20, B has out=20.
    # At A: x1 + x2 - x3 = 20.
    # Raw lstsq gives x1=20/3, x2=20/3, x3=-20/3 (negative x3!).
    # Solver must NOT use lstsq as proof; Simplex finds a valid >= 0 solution and verifies it!
    multi_net = TrafficNetwork.create(
        junctions=[
            Junction("A", incoming=20, outgoing=0),
            Junction("B", incoming=0, outgoing=20),
        ],
        roads=[
            Road("x1", "A", "B"),
            Road("x2", "A", "B"),
            Road("x3", "B", "A"),
        ],
    )
    multi_res = solve_traffic_network(multi_net)
    assert multi_res.solution_type == SolutionType.MULTIPLE_SOLUTIONS
    assert multi_res.particular_solution["x3"] < 0  # lstsq has negative flow
    assert multi_res.is_physically_valid is True
    assert multi_res.flows is not None
    assert all(val >= 0.0 for val in multi_res.flows.values())
    assert multi_res.all_verified is True
    assert len(multi_res.verifications) == 2
    assert all(v.is_balanced for v in multi_res.verifications)
