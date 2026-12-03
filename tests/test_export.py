"""Unit tests for CSV export helpers across all solution scenarios."""

import csv
import io

from src.export import build_full_report_csv, build_road_flows_csv
from src.models import Junction, Road, TrafficNetwork
from src.solver import solve_traffic_network


def _parse_csv(csv_text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(csv_text)))


def test_unique_solution_road_flows_and_full_report_csv():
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

    road_rows = _parse_csv(build_road_flows_csv(network, result))
    assert road_rows[0] == [
        "Road",
        "Source",
        "Destination",
        "Direction",
        "Flow",
        "Physical Check",
        "Notes",
    ]
    assert road_rows[1][:6] == ["x1", "A", "B", "A → B", "100", "Valid"]
    assert road_rows[2][:6] == ["x2", "B", "C", "B → C", "80", "Valid"]

    report_text = build_full_report_csv(network, result)
    assert "[Section A: Solution Summary]" in report_text
    assert "[Section B: Junction Details]" in report_text
    assert "[Section C: Road Details]" in report_text
    assert "[Section D: Mathematical Equations]" in report_text
    assert "[Section E: Parametric Information]" in report_text
    assert "Project Name,SmartFlow" in report_text
    assert "Unique Solution" in report_text
    assert "Verification Status,Verified" in report_text
    assert "x1,A,B,100,Valid" in report_text


def test_multiple_solutions_csv_includes_representative_label_and_parametric_info():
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

    road_rows = _parse_csv(build_road_flows_csv(network, result))
    assert len(road_rows) == 5
    for row in road_rows[1:]:
        assert "Representative nonnegative solution" in row[6]
        assert float(row[4]) >= 0.0

    report_text = build_full_report_csv(network, result)
    assert "Multiple Solutions" in report_text
    assert "Free Variables,x4" in report_text
    assert "0 <= x4 <= 300" in report_text
    assert "Representative nonnegative sample (not the only solution)" in report_text
    assert "x4 (free parameter)" in report_text


def test_no_solution_csv_does_not_invent_flows():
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

    road_rows = _parse_csv(build_road_flows_csv(network, result))
    assert road_rows[1] == [
        "x",
        "A",
        "B",
        "A → B",
        "N/A",
        "No Solution",
        "No solution exists — equations are inconsistent",
    ]

    report_text = build_full_report_csv(network, result)
    assert "No Solution (Inconsistent System)" in report_text
    assert "Contradiction Detail 1" in report_text
    assert "x,A,B,N/A,No Solution" in report_text
    assert "Verification Status,Not Verified" in report_text


def test_negative_flow_csv_preserves_negative_value_and_flags_invalid():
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

    road_rows = _parse_csv(build_road_flows_csv(network, result))
    assert road_rows[1][:6] == ["x", "A", "B", "A → B", "-5", "Invalid"]

    report_text = build_full_report_csv(network, result)
    assert "Physically Invalid (Negative Flow)" in report_text
    assert "x,A,B,-5,Invalid (Negative Flow)" in report_text


def test_custom_network_exports_actual_current_data():
    network = TrafficNetwork.create(
        junctions=[
            Junction("NorthGate", incoming=125, outgoing=25),
            Junction("Plaza", incoming=0, outgoing=100),
        ],
        roads=[
            Road("MainSt", "NorthGate", "Plaza"),
        ],
    )
    result = solve_traffic_network(network)

    road_rows = _parse_csv(build_road_flows_csv(network, result))
    assert road_rows[1][:6] == [
        "MainSt",
        "NorthGate",
        "Plaza",
        "NorthGate → Plaza",
        "100",
        "Valid",
    ]

    report_text = build_full_report_csv(network, result)
    assert "NorthGate,125,25,125,125,0,Yes" in report_text
    assert "MainSt,NorthGate,Plaza,100,Valid" in report_text
