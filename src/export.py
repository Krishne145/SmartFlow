"""CSV export helpers for SmartFlow — City Traffic Flow Solver."""

from __future__ import annotations

import csv
import io

from src.models import TrafficNetwork
from src.solver import SolutionType, SolveResult


def _format_export_number(value: float) -> str:
    """Format numbers cleanly without losing negative signs or precision."""
    if abs(value) < 1e-12:
        return "0"
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6g}"


def _solution_classification_label(result: SolveResult) -> str:
    """Return a readable solution classification label."""
    if result.solution_type == SolutionType.UNIQUE:
        return "Unique Solution"
    if result.solution_type == SolutionType.NO_SOLUTION:
        return "No Solution (Inconsistent System)"
    return "Multiple Solutions (Underdetermined System)"


def _physical_validity_label(result: SolveResult) -> str:
    """Return a readable physical validity label."""
    if result.solution_type == SolutionType.NO_SOLUTION:
        return "Inconsistent (No Solution)"
    if result.is_physically_valid:
        return "Physically Valid"
    if result.negative_flows:
        return "Physically Invalid (Negative Flow)"
    return "No Physically Valid Nonnegative Solution"


def build_road_flows_csv(network: TrafficNetwork, result: SolveResult) -> str:
    """
    Build UTF-8 CSV content for Button 1: Download Road Flows (CSV).

    Handles all four solution scenarios:
    - Unique solution: exports exact calculated flows (preserving negative flows).
    - Multiple solutions (valid sample): labels assignment as a representative sample.
    - Negative flow: preserves exact negative value and marks Physical Check as Invalid.
    - No solution / no nonnegative assignment: never invents flow values.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "Road",
            "Source",
            "Destination",
            "Direction",
            "Flow",
            "Physical Check",
            "Notes",
        ]
    )

    is_multiple = result.solution_type == SolutionType.MULTIPLE_SOLUTIONS

    for road in network.roads:
        direction = f"{road.from_junction} → {road.to_junction}"

        if result.flows is None:
            if result.solution_type == SolutionType.NO_SOLUTION:
                note = "No solution exists — equations are inconsistent"
                check = "No Solution"
            else:
                note = "No physically valid nonnegative solution exists"
                check = "Invalid"
            writer.writerow(
                [
                    road.name,
                    road.from_junction,
                    road.to_junction,
                    direction,
                    "N/A",
                    check,
                    note,
                ]
            )
            continue

        flow_val = result.flows[road.name]
        physical_check = "Valid" if flow_val >= 0 else "Invalid"
        if is_multiple:
            note = "Representative nonnegative solution (multiple solutions exist; not unique)"
        elif flow_val < 0:
            note = "Unique mathematical solution is physically invalid (negative flow)"
        else:
            note = "Unique solution"

        writer.writerow(
            [
                road.name,
                road.from_junction,
                road.to_junction,
                direction,
                _format_export_number(flow_val),
                physical_check,
                note,
            ]
        )

    return buffer.getvalue()


def build_full_report_csv(network: TrafficNetwork, result: SolveResult) -> str:
    """
    Build UTF-8 CSV content for Button 2: Download Full Report (CSV).

    Contains sections A (Solution Summary), B (Junction Details),
    C (Road Details), D (Mathematical Equations), and E (Parametric Information).
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    # --- Section A: Solution Summary ---
    writer.writerow(["[Section A: Solution Summary]"])
    writer.writerow(["Field", "Value"])
    writer.writerow(["Project Name", "SmartFlow"])
    writer.writerow(["Solution Classification", _solution_classification_label(result)])
    writer.writerow(["Physical Validity", _physical_validity_label(result)])
    writer.writerow(["Rank of Coefficient Matrix A", result.rank_A])
    writer.writerow(["Rank of Augmented Matrix [A|B]", result.rank_augmented])
    writer.writerow(["Number of Junctions", len(network.junctions)])
    writer.writerow(["Number of Unknown Roads", len(network.roads)])
    writer.writerow(["Maximum Residual", f"{result.max_residual:.6e}"])
    writer.writerow(
        ["Verification Status", "Verified" if result.all_verified else "Not Verified"]
    )
    writer.writerow(["Summary", result.summary])

    if result.solution_type == SolutionType.NO_SOLUTION and result.contradiction_details:
        for idx, detail in enumerate(result.contradiction_details, start=1):
            writer.writerow([f"Contradiction Detail {idx}", detail])

    writer.writerow([])

    # --- Section B: Junction Details ---
    writer.writerow(["[Section B: Junction Details]"])
    writer.writerow(
        [
            "Junction",
            "Known Incoming",
            "Known Outgoing",
            "Total Entering",
            "Total Leaving",
            "Difference",
            "Balanced",
        ]
    )
    verification_map = {v.junction_name: v for v in result.verifications}
    for junction in network.junctions:
        ver = verification_map.get(junction.name)
        if ver is None:
            writer.writerow(
                [
                    junction.name,
                    _format_export_number(junction.incoming),
                    _format_export_number(junction.outgoing),
                    "N/A",
                    "N/A",
                    "N/A",
                    "No (Unavailable)",
                ]
            )
        else:
            writer.writerow(
                [
                    junction.name,
                    _format_export_number(junction.incoming),
                    _format_export_number(junction.outgoing),
                    _format_export_number(ver.total_entering),
                    _format_export_number(ver.total_leaving),
                    _format_export_number(ver.difference),
                    "Yes" if ver.is_balanced else "No",
                ]
            )

    writer.writerow([])

    # --- Section C: Road Details ---
    writer.writerow(["[Section C: Road Details]"])
    writer.writerow(
        [
            "Road",
            "Source",
            "Destination",
            "Calculated Flow",
            "Physical Validity",
            "Notes",
        ]
    )
    is_multiple = result.solution_type == SolutionType.MULTIPLE_SOLUTIONS
    for road in network.roads:
        if result.flows is None:
            if result.solution_type == SolutionType.NO_SOLUTION:
                validity = "No Solution"
                note = "No solution exists — equations are inconsistent"
            else:
                validity = "No Physically Valid Solution"
                note = "No nonnegative assignment satisfies the equations"
            writer.writerow(
                [
                    road.name,
                    road.from_junction,
                    road.to_junction,
                    "N/A",
                    validity,
                    note,
                ]
            )
        else:
            flow_val = result.flows[road.name]
            validity = "Valid" if flow_val >= 0 else "Invalid (Negative Flow)"
            note = (
                "Representative nonnegative sample (not the only solution)"
                if is_multiple
                else (
                    "Mathematically unique, physically invalid negative flow"
                    if flow_val < 0
                    else "Unique solution"
                )
            )
            writer.writerow(
                [
                    road.name,
                    road.from_junction,
                    road.to_junction,
                    _format_export_number(flow_val),
                    validity,
                    note,
                ]
            )

    writer.writerow([])

    # --- Section D: Mathematical Equations ---
    writer.writerow(["[Section D: Mathematical Equations]"])
    writer.writerow(["Junction", "Conservation Equation", "Standard AX = B Equation"])
    for eq in result.system.equations:
        writer.writerow([eq.junction_name, eq.balance_equation, eq.standard_equation])

    writer.writerow([])

    # --- Section E: Parametric Information ---
    writer.writerow(["[Section E: Parametric Information]"])
    if result.solution_type == SolutionType.MULTIPLE_SOLUTIONS:
        writer.writerow(
            [
                "Free Variables",
                ", ".join(result.free_variables) if result.free_variables else "None",
            ]
        )
        if result.free_variable_bounds is not None:
            bounds = result.free_variable_bounds
            upper = (
                "infinity"
                if bounds.max_value == float("inf")
                else _format_export_number(bounds.max_value)
            )
            writer.writerow(
                [
                    "Nonnegative Feasibility Range",
                    f"{_format_export_number(bounds.min_value)} <= {bounds.variable_name} <= {upper}",
                ]
            )
        else:
            writer.writerow(
                [
                    "Nonnegative Feasibility Range",
                    "No nonnegative range exists"
                    if not result.is_physically_valid
                    else "Multiple free variables (see expressions below)",
                ]
            )

        writer.writerow(["Road", "Parametric Expression"])
        for road_name, expr in result.parametric_expressions.items():
            writer.writerow([road_name, expr])
    else:
        writer.writerow(
            [
                "Status",
                "Not applicable (system does not have multiple solutions).",
            ]
        )

    return buffer.getvalue()
