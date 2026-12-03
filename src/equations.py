"""Generate traffic conservation equations and matrix form AX = B."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.models import Junction, Road, TrafficNetwork


def _format_number(value: float) -> str:
    """Format whole numbers cleanly without trailing '.0'."""
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.4g}"


def _format_sum_terms(terms: list[str], constant: float) -> str:
    """Format a sum of non-negative terms and an optional known constant."""
    parts: list[str] = []
    if constant > 0 or not terms:
        parts.append(_format_number(constant))
    parts.extend(terms)
    return " + ".join(parts)


def _format_linear_lhs(coefficients: np.ndarray, variable_names: tuple[str, ...]) -> str:
    """Format the left-hand side of a linear row in AX = B."""
    pieces: list[str] = []
    for coeff, var_name in zip(coefficients, variable_names):
        if abs(coeff) < 1e-12:
            continue
        sign = "+" if coeff > 0 else "-"
        magnitude = abs(coeff)
        coeff_str = "" if abs(magnitude - 1.0) < 1e-12 else f"{_format_number(magnitude)}*"
        term = f"{coeff_str}{var_name}"
        if not pieces:
            pieces.append(term if coeff > 0 else f"-{term}")
        else:
            pieces.append(f" {sign} {term}")
    return "".join(pieces) if pieces else "0"


@dataclass(frozen=True)
class JunctionEquation:
    """Stores both the conservation view and standard AX = B form for one junction."""

    junction_name: str
    balance_equation: str
    standard_equation: str


@dataclass(frozen=True)
class LinearSystem:
    """Matrix representation AX = B of a traffic network."""

    A: np.ndarray
    B: np.ndarray
    variable_names: tuple[str, ...]
    junction_names: tuple[str, ...]
    equations: tuple[JunctionEquation, ...]


def build_linear_system(network: TrafficNetwork) -> LinearSystem:
    """
    Build the linear system AX = B from a validated TrafficNetwork.

    At each junction:
        known_in + sum(entering roads) = known_out + sum(leaving roads)
    Rearranged into standard form AX = B (incoming-minus-outgoing balance):
        sum(leaving roads) - sum(entering roads) = known_in - known_out

    Coefficients in A:
        +1 for unknown outgoing roads (from_junction == junction.name)
        -1 for unknown incoming roads (to_junction == junction.name)
    """
    num_junctions = len(network.junctions)
    num_roads = len(network.roads)

    A = np.zeros((num_junctions, num_roads), dtype=float)
    B = np.zeros(num_junctions, dtype=float)

    variable_names = tuple(road.name for road in network.roads)
    junction_names = tuple(junction.name for junction in network.junctions)
    road_index = {road.name: idx for idx, road in enumerate(network.roads)}

    equations: list[JunctionEquation] = []

    for row_idx, junction in enumerate(network.junctions):
        entering_terms: list[str] = []
        leaving_terms: list[str] = []

        for road in network.roads:
            col_idx = road_index[road.name]
            if road.from_junction == junction.name:
                A[row_idx, col_idx] += 1.0
                leaving_terms.append(road.name)
            if road.to_junction == junction.name:
                A[row_idx, col_idx] -= 1.0
                entering_terms.append(road.name)

        B[row_idx] = junction.incoming - junction.outgoing

        lhs_balance = _format_sum_terms(entering_terms, junction.incoming)
        rhs_balance = _format_sum_terms(leaving_terms, junction.outgoing)
        balance_eq = f"{junction.name}: {lhs_balance} = {rhs_balance}"

        lhs_standard = _format_linear_lhs(A[row_idx], variable_names)
        standard_eq = f"{lhs_standard} = {_format_number(B[row_idx])}"

        equations.append(
            JunctionEquation(
                junction_name=junction.name,
                balance_equation=balance_eq,
                standard_equation=standard_eq,
            )
        )

    return LinearSystem(
        A=A,
        B=B,
        variable_names=variable_names,
        junction_names=junction_names,
        equations=tuple(equations),
    )
