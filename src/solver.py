"""Linear algebra solver for city traffic networks using NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from src.equations import LinearSystem, _format_number, build_linear_system
from src.models import TrafficNetwork

TOL = 1e-9
RESIDUAL_TOL = 1e-6


class SolutionType(str, Enum):
    """Classification of the linear system AX = B."""

    UNIQUE = "unique"
    NO_SOLUTION = "no_solution"
    MULTIPLE_SOLUTIONS = "multiple_solutions"


@dataclass(frozen=True)
class JunctionVerification:
    """Verification result obtained by substituting solved flows back into a junction."""

    junction_name: str
    total_entering: float
    total_leaving: float
    difference: float
    is_balanced: bool


@dataclass(frozen=True)
class FreeVariableBounds:
    """Feasible nonnegative interval for a single free variable in an underdetermined system."""

    variable_name: str
    min_value: float
    max_value: float  # float("inf") when unbounded above


@dataclass(frozen=True)
class SolveResult:
    """Complete mathematical and physical analysis of a traffic network."""

    system: LinearSystem
    solution_type: SolutionType
    rank_A: int
    rank_augmented: int
    num_unknowns: int
    flows: dict[str, float] | None
    particular_solution: dict[str, float] | None
    free_variables: tuple[str, ...]
    parametric_expressions: dict[str, str]
    free_variable_bounds: FreeVariableBounds | None
    is_physically_valid: bool
    negative_flows: tuple[str, ...]
    verifications: tuple[JunctionVerification, ...]
    all_verified: bool
    max_residual: float
    summary: str
    contradiction_details: tuple[str, ...] = ()


def _clean_zero(value: float, tol: float = TOL) -> float:
    """Clamp tiny floating-point noise near zero or exact integers."""
    if abs(value) < tol:
        return 0.0
    nearest_int = round(value)
    if abs(value - nearest_int) < 1e-11:
        return float(nearest_int)
    return float(value)


def _compute_rref(
    A: np.ndarray, B: np.ndarray, tol: float = TOL
) -> tuple[np.ndarray, list[int]]:
    """
    Compute the Reduced Row Echelon Form (RREF) of the augmented matrix [A | B].

    Returns:
        rref: Augmented matrix in RREF with shape (m, n + 1).
        pivot_cols: Column indices (in 0..n-1) corresponding to pivot variables.
    """
    m, n = A.shape
    rref = np.column_stack([A.astype(float, copy=True), B.astype(float, copy=True)])
    pivot_cols: list[int] = []
    pivot_row = 0

    for col in range(n):
        if pivot_row >= m:
            break

        # Partial pivoting for numerical stability.
        best_row = pivot_row + int(np.argmax(np.abs(rref[pivot_row:, col])))
        if abs(rref[best_row, col]) <= tol:
            continue

        if best_row != pivot_row:
            rref[[pivot_row, best_row]] = rref[[best_row, pivot_row]]

        rref[pivot_row] = rref[pivot_row] / rref[pivot_row, col]

        for row in range(m):
            if row != pivot_row and abs(rref[row, col]) > tol:
                rref[row] = rref[row] - rref[row, col] * rref[pivot_row]

        pivot_cols.append(col)
        pivot_row += 1

    rref[np.abs(rref) < tol] = 0.0
    return rref, pivot_cols


def _build_parametric_expressions(
    rref: np.ndarray,
    pivot_cols: list[int],
    variable_names: tuple[str, ...],
    tol: float = TOL,
) -> tuple[tuple[str, ...], dict[str, str], FreeVariableBounds | None]:
    """
    Build human-readable parametric formulas from RREF for underdetermined systems.

    If there is exactly one free variable, also compute its exact nonnegative bounds.
    """
    n = len(variable_names)
    pivot_set = set(pivot_cols)
    free_cols = [col for col in range(n) if col not in pivot_set]
    free_variables = tuple(variable_names[col] for col in free_cols)

    expressions: dict[str, str] = {}
    for col in free_cols:
        name = variable_names[col]
        expressions[name] = f"{name} (free parameter)"

    # Map each basic variable to: constant + sum(coeff * free_var).
    basic_coefficients: dict[int, tuple[float, dict[int, float]]] = {}
    for row_idx, pcol in enumerate(pivot_cols):
        const = _clean_zero(float(rref[row_idx, -1]), tol)
        coeffs: dict[int, float] = {}
        parts: list[str] = []

        if abs(const) > tol:
            parts.append(_format_number(const))

        for fcol in free_cols:
            # From x_p + sum(rref[row, fcol] * x_f) = rhs => x_p = rhs - sum(rref[row, fcol] * x_f)
            coeff = _clean_zero(-float(rref[row_idx, fcol]), tol)
            if abs(coeff) <= tol:
                continue
            coeffs[fcol] = coeff
            f_name = variable_names[fcol]
            mag = abs(coeff)
            coeff_str = "" if abs(mag - 1.0) <= tol else f"{_format_number(mag)}*"
            term = f"{coeff_str}{f_name}"
            if not parts:
                parts.append(term if coeff > 0 else f"-{term}")
            else:
                parts.append(f" + {term}" if coeff > 0 else f" - {term}")

        expressions[variable_names[pcol]] = "".join(parts) if parts else "0"
        basic_coefficients[pcol] = (const, coeffs)

    # When there is exactly 1 free variable t, each x_i = c_i + k_i * t >= 0 gives exact bounds.
    bounds: FreeVariableBounds | None = None
    if len(free_cols) == 1:
        fcol = free_cols[0]
        min_t = 0.0
        max_t = float("inf")
        feasible = True

        for pcol in pivot_cols:
            const, coeffs = basic_coefficients[pcol]
            k = coeffs.get(fcol, 0.0)
            if abs(k) <= tol:
                if const < -tol:
                    feasible = False
                    break
            elif k > 0:
                min_t = max(min_t, -const / k)
            else:
                max_t = min(max_t, -const / k)

        if feasible and min_t <= max_t + tol:
            if min_t > max_t:
                min_t = max_t
            bounds = FreeVariableBounds(
                variable_name=variable_names[fcol],
                min_value=_clean_zero(min_t, tol),
                max_value=float("inf") if not np.isfinite(max_t) else _clean_zero(max_t, tol),
            )

    return free_variables, expressions, bounds


def _find_nonnegative_solution(
    A: np.ndarray, B: np.ndarray, tol: float = 1e-8
) -> np.ndarray | None:
    """
    Find a nonnegative solution x >= 0 to AX = B using Phase-I Simplex with Bland's rule.

    Returns a valid vector x >= 0 if one exists, or None if no nonnegative flow satisfies AX = B.
    """
    rref, pivot_cols = _compute_rref(A, B, tol=TOL)
    r = len(pivot_cols)
    n = A.shape[1]

    if r == 0:
        return np.zeros(n, dtype=float)

    # Extract linearly independent rows from RREF (guaranteed full row rank r).
    A_ind = rref[:r, :n].copy()
    B_ind = rref[:r, -1].copy()

    # Ensure RHS >= 0 so artificial variables start nonnegative.
    for i in range(r):
        if B_ind[i] < 0:
            A_ind[i] *= -1.0
            B_ind[i] *= -1.0

    # Build Phase-I tableau: [A_ind | I_r | B_ind], maximizing z = -sum(artificial).
    tableau = np.zeros((r + 1, n + r + 1), dtype=float)
    tableau[:r, :n] = A_ind
    tableau[:r, n : n + r] = np.eye(r, dtype=float)
    tableau[:r, -1] = B_ind

    tableau[r, :n] = -np.sum(A_ind, axis=0)
    tableau[r, -1] = -np.sum(B_ind)

    basis = list(range(n, n + r))
    max_iterations = max(200, 20 * (n + r))

    for _ in range(max_iterations):
        # Bland's rule: first column with negative reduced cost.
        entering = -1
        for col in range(n + r):
            if tableau[r, col] < -tol:
                entering = col
                break
        if entering == -1:
            break

        # Minimum ratio test with Bland's tie-breaking on basis index.
        leaving = -1
        best_ratio = float("inf")
        for row in range(r):
            pivot_val = tableau[row, entering]
            if pivot_val > tol:
                ratio = max(0.0, tableau[row, -1]) / pivot_val
                if ratio < best_ratio - tol or (
                    abs(ratio - best_ratio) <= tol and basis[row] < basis[leaving]
                ):
                    best_ratio = ratio
                    leaving = row

        if leaving == -1:
            break

        tableau[leaving] = tableau[leaving] / tableau[leaving, entering]
        for row in range(r + 1):
            if row != leaving and abs(tableau[row, entering]) > 1e-12:
                tableau[row] = tableau[row] - tableau[row, entering] * tableau[leaving]
        basis[leaving] = entering

    # Objective z = -sum(s_i); feasible iff sum(s_i) == 0 (i.e. z >= -tol).
    if tableau[r, -1] < -1e-6:
        return None

    x = np.zeros(n, dtype=float)
    for row, var_idx in enumerate(basis):
        if var_idx < n:
            x[var_idx] = _clean_zero(float(tableau[row, -1]), tol=1e-8)

    if np.any(x < -1e-6):
        return None
    x = np.maximum(x, 0.0)

    # Confirm the candidate actually satisfies the original AX = B.
    scale = max(1.0, float(np.max(np.abs(B))) if B.size else 1.0)
    if np.max(np.abs(A @ x - B)) > 1e-5 * scale:
        return None
    return x


def verify_solution(
    network: TrafficNetwork, flows: dict[str, float]
) -> tuple[tuple[JunctionVerification, ...], bool, float]:
    """
    Substitute calculated road flows directly back into each original junction rule:
        total_entering = known_incoming + sum(entering road flows)
        total_leaving  = known_outgoing + sum(leaving road flows)
    """
    verifications: list[JunctionVerification] = []
    max_residual = 0.0
    all_verified = True

    for junction in network.junctions:
        entering_roads = sum(
            flows[road.name] for road in network.roads if road.to_junction == junction.name
        )
        leaving_roads = sum(
            flows[road.name] for road in network.roads if road.from_junction == junction.name
        )

        total_entering = _clean_zero(junction.incoming + entering_roads)
        total_leaving = _clean_zero(junction.outgoing + leaving_roads)
        diff = _clean_zero(total_entering - total_leaving)

        scale = max(1.0, abs(total_entering), abs(total_leaving))
        balanced = abs(diff) <= RESIDUAL_TOL * scale
        if not balanced:
            all_verified = False

        max_residual = max(max_residual, abs(diff))
        verifications.append(
            JunctionVerification(
                junction_name=junction.name,
                total_entering=total_entering,
                total_leaving=total_leaving,
                difference=diff,
                is_balanced=balanced,
            )
        )

    return tuple(verifications), all_verified, max_residual


def _explain_contradictions(
    network: TrafficNetwork, system: LinearSystem, tol: float = TOL
) -> tuple[str, ...]:
    """
    Identify why an inconsistent system has no solution.

    Reports any network-wide inflow/outflow mismatch and uses RREF on [A | B | I_m]
    to trace which junction equations combine into a contradiction (0 = nonzero).
    """
    details: list[str] = []

    total_in = sum(j.incoming for j in network.junctions)
    total_out = sum(j.outgoing for j in network.junctions)
    if abs(total_in - total_out) > tol:
        details.append(
            f"Network-wide imbalance: total known incoming ({_format_number(total_in)}) "
            f"!= total known outgoing ({_format_number(total_out)})."
        )

    A = system.A
    B = system.B
    m, n = A.shape
    tracker_rref = np.column_stack(
        [A.astype(float, copy=True), B.astype(float, copy=True), np.eye(m, dtype=float)]
    )

    pivot_row = 0
    for col in range(n):
        if pivot_row >= m:
            break
        best_row = pivot_row + int(np.argmax(np.abs(tracker_rref[pivot_row:, col])))
        if abs(tracker_rref[best_row, col]) <= tol:
            continue
        if best_row != pivot_row:
            tracker_rref[[pivot_row, best_row]] = tracker_rref[[best_row, pivot_row]]
        tracker_rref[pivot_row] /= tracker_rref[pivot_row, col]
        for row in range(m):
            if row != pivot_row and abs(tracker_rref[row, col]) > tol:
                tracker_rref[row] -= tracker_rref[row, col] * tracker_rref[pivot_row]
        pivot_row += 1

    for row in range(m):
        if np.all(np.abs(tracker_rref[row, :n]) <= tol) and abs(tracker_rref[row, n]) > tol:
            rhs_val = _clean_zero(float(tracker_rref[row, n]), tol)
            weights = tracker_rref[row, n + 1 :]
            involved = [
                f"{system.equations[j].junction_name} ({system.equations[j].standard_equation})"
                for j in range(m)
                if abs(weights[j]) > tol
            ]
            details.append(
                f"Contradiction from {', '.join(involved)}: "
                f"combining these equations gives 0 = {_format_number(rhs_val)}."
            )

    if not details:
        details.append("System rows are algebraically inconsistent (rank(A) != rank([A | B])).")

    return tuple(details)


def solve_traffic_network(network: TrafficNetwork) -> SolveResult:
    """
    Solve the city traffic flow system AX = B for a validated TrafficNetwork.

    Classifies the system by comparing matrix ranks of A and [A | B]:
    1. rank(A) != rank([A | B])      -> No solution (inconsistent)
    2. rank(A) == rank([A | B]) == n -> Unique solution
    3. rank(A) == rank([A | B]) < n  -> Multiple solutions (underdetermined)

    Also checks physical feasibility (nonnegative flows >= 0) and verifies
    computed values directly against every original junction conservation rule.
    """
    system = build_linear_system(network)
    A = system.A
    B = system.B
    n = len(system.variable_names)

    # Compute rank(A) and rank([A | B]) using SVD singular values with consistent tolerance.
    singular_values = np.linalg.svd(A, compute_uv=False)
    max_s = float(singular_values[0]) if singular_values.size > 0 else 0.0
    rank_tol = max(TOL, max(A.shape) * np.finfo(float).eps * max(1.0, max_s))
    rank_A = int(np.sum(singular_values > rank_tol))

    augmented = np.column_stack([A, B])
    aug_singular = np.linalg.svd(augmented, compute_uv=False)
    max_aug_s = float(aug_singular[0]) if aug_singular.size > 0 else 0.0
    aug_tol = max(TOL, max(augmented.shape) * np.finfo(float).eps * max(1.0, max_aug_s))
    rank_AB = int(np.sum(aug_singular > aug_tol))

    x_lstsq, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
    residual_norm = float(np.max(np.abs(A @ x_lstsq - B))) if B.size else 0.0

    # Case 1: Inconsistent system if rank(A) differs from rank([A | B]).
    if rank_A != rank_AB:
        contradictions = _explain_contradictions(network, system)
        return SolveResult(
            system=system,
            solution_type=SolutionType.NO_SOLUTION,
            rank_A=rank_A,
            rank_augmented=rank_AB,
            num_unknowns=n,
            flows=None,
            particular_solution=None,
            free_variables=(),
            parametric_expressions={},
            free_variable_bounds=None,
            is_physically_valid=False,
            negative_flows=(),
            verifications=(),
            all_verified=False,
            max_residual=residual_norm,
            summary="No solution: " + " ".join(contradictions),
            contradiction_details=contradictions,
        )

    # Case 2: Unique solution (rank(A) == rank([A | B]) == n).
    if rank_A == n:
        flows = {
            name: _clean_zero(float(val))
            for name, val in zip(system.variable_names, x_lstsq)
        }
        negative = tuple(name for name, val in flows.items() if val < -TOL)
        is_valid = len(negative) == 0
        verifications, all_verified, max_res = verify_solution(network, flows)

        if is_valid:
            summary = "Unique, physically valid solution found (all road flows are >= 0)."
        else:
            neg_str = ", ".join(negative)
            summary = (
                f"Unique mathematical solution found, but it is physically invalid "
                f"because road(s) [{neg_str}] have negative traffic flow."
            )

        return SolveResult(
            system=system,
            solution_type=SolutionType.UNIQUE,
            rank_A=rank_A,
            rank_augmented=rank_AB,
            num_unknowns=n,
            flows=flows,
            particular_solution=flows,
            free_variables=(),
            parametric_expressions={},
            free_variable_bounds=None,
            is_physically_valid=is_valid,
            negative_flows=negative,
            verifications=verifications,
            all_verified=all_verified,
            max_residual=max_res,
            summary=summary,
        )

    # Case 3: Underdetermined consistent system (Multiple Solutions).
    rref, pivot_cols = _compute_rref(A, B)
    free_vars, parametric_exprs, bounds = _build_parametric_expressions(
        rref, pivot_cols, system.variable_names
    )

    particular = {
        name: _clean_zero(float(val))
        for name, val in zip(system.variable_names, x_lstsq)
    }

    nonneg_vec = _find_nonnegative_solution(A, B)
    if nonneg_vec is not None:
        flows = {
            name: _clean_zero(float(val))
            for name, val in zip(system.variable_names, nonneg_vec)
        }
        verifications, all_verified, max_res = verify_solution(network, flows)
        summary = (
            f"Multiple solutions exist ({len(free_vars)} free parameter(s): "
            f"{', '.join(free_vars)}). At least one physically valid (nonnegative) "
            f"flow assignment exists; a valid sample solution is provided."
        )
        return SolveResult(
            system=system,
            solution_type=SolutionType.MULTIPLE_SOLUTIONS,
            rank_A=rank_A,
            rank_augmented=rank_AB,
            num_unknowns=n,
            flows=flows,
            particular_solution=particular,
            free_variables=free_vars,
            parametric_expressions=parametric_exprs,
            free_variable_bounds=bounds,
            is_physically_valid=True,
            negative_flows=(),
            verifications=verifications,
            all_verified=all_verified,
            max_residual=max_res,
            summary=summary,
        )

    negative = tuple(name for name, val in particular.items() if val < -TOL)
    return SolveResult(
        system=system,
        solution_type=SolutionType.MULTIPLE_SOLUTIONS,
        rank_A=rank_A,
        rank_augmented=rank_AB,
        num_unknowns=n,
        flows=None,
        particular_solution=particular,
        free_variables=free_vars,
        parametric_expressions=parametric_exprs,
        free_variable_bounds=None,
        is_physically_valid=False,
        negative_flows=negative,
        verifications=(),
        all_verified=False,
        max_residual=residual_norm,
        summary=(
            "Multiple mathematical solutions exist, but NO physically valid solution "
            "exists where all road flows are nonnegative (>= 0)."
        ),
    )
