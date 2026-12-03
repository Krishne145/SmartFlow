"""Automated Streamlit UI tests using AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _click_button(at: AppTest, label: str) -> AppTest:
    """Find a button by its visible label, click it, and run the app."""
    for btn in at.button:
        if btn.label == label:
            return btn.click().run()
    raise AssertionError(f"Button with label '{label}' not found.")


def test_app_loads_and_solves_default_unique_network():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception
    assert any(
        "City Traffic Flow Solver" in elem.value
        for elem in [*at.title, *at.markdown]
    )

    at = _click_button(at, "Calculate Traffic Flow")
    assert not at.exception
    assert any("Unique Solution" in s.value for s in at.success)


def test_app_handles_multiple_solutions_preset():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.selectbox[0].set_value("Multiple Solutions (4-Junction Loop)").run()
    at = _click_button(at, "Load Selected Network")
    at = _click_button(at, "Calculate Traffic Flow")

    assert not at.exception
    assert any("Multiple Solutions" in msg.value for msg in at.info)


def test_app_handles_no_solution_preset_with_contradiction():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.selectbox[0].set_value("No Solution (Inconsistent Flows)").run()
    at = _click_button(at, "Load Selected Network")
    at = _click_button(at, "Calculate Traffic Flow")

    assert not at.exception
    assert any("No Solution" in err.value for err in at.error)


def test_app_flags_physically_invalid_negative_flow_preset():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.selectbox[0].set_value("Physically Invalid (Negative Flow)").run()
    at = _click_button(at, "Load Selected Network")
    at = _click_button(at, "Calculate Traffic Flow")

    assert not at.exception
    assert any("No Physically Valid Solution" in warn.value for warn in at.warning)


def test_app_handles_empty_network_error_cleanly():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at = _click_button(at, "Clear All")
    at = _click_button(at, "Calculate Traffic Flow")

    assert not at.exception
    assert any("Input Error" in err.value for err in at.error)


def test_app_add_junction_and_road_then_solve():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at = _click_button(at, "Clear All")

    # Add junction J1 (in=50, out=0)
    at.text_input[0].set_value("J1")
    at.number_input[0].set_value(50.0)
    at.number_input[1].set_value(0.0)
    at = _click_button(at, "Add Junction")

    # Add junction J2 (in=0, out=50)
    at.text_input[0].set_value("J2")
    at.number_input[0].set_value(0.0)
    at.number_input[1].set_value(50.0)
    at = _click_button(at, "Add Junction")

    # Add road r1 from J1 to J2
    at.text_input[1].set_value("r1")
    at = _click_button(at, "Add Road")

    at = _click_button(at, "Calculate Traffic Flow")
    assert not at.exception
    assert any("Unique Solution" in s.value for s in at.success)


def test_app_toggles_light_and_dark_mode():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert at.session_state["theme"] == "dark"

    at = _click_button(at, "Switch to Light Mode")
    assert not at.exception
    assert at.session_state["theme"] == "light"

    at = _click_button(at, "Calculate Traffic Flow")
    assert not at.exception
    assert any("Unique Solution" in s.value for s in at.success)

    at = _click_button(at, "Switch to Dark Mode")
    assert not at.exception
    assert at.session_state["theme"] == "dark"


def test_app_shows_csv_download_buttons_and_disables_road_flows_on_no_solution():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert len(at.get("download_button")) == 0

    # Unique solution: both download buttons enabled
    at = _click_button(at, "Calculate Traffic Flow")
    dls = at.get("download_button")
    assert len(dls) == 2
    assert [d.proto.label for d in dls] == [
        "Download Road Flows (CSV)",
        "Download Full Report (CSV)",
    ]
    assert dls[0].proto.disabled is False
    assert dls[1].proto.disabled is False

    # No solution: Road Flows CSV disabled, Full Report CSV enabled
    at.sidebar.selectbox[0].set_value("No Solution (Inconsistent Flows)").run()
    at = _click_button(at, "Load Selected Network")
    at = _click_button(at, "Calculate Traffic Flow")
    dls = at.get("download_button")
    assert len(dls) == 2
    assert dls[0].proto.disabled is True
    assert dls[1].proto.disabled is False


def test_app_invalidates_stale_exports_when_network_changes():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at = _click_button(at, "Calculate Traffic Flow")
    assert len(at.get("download_button")) == 2
    assert at.session_state["solve_result"] is not None

    # Adding a new junction must clear solve_result and hide download buttons
    at.text_input[0].set_value("Z")
    at.number_input[0].set_value(10.0)
    at.number_input[1].set_value(10.0)
    at = _click_button(at, "Add Junction")

    assert not at.exception
    assert at.session_state["solve_result"] is None
    assert at.session_state["solved_network"] is None
    assert len(at.get("download_button")) == 0

