# City Traffic Flow Solver

A Python and Streamlit application that models city road networks as systems of linear equations using the traffic conservation rule:

> **Vehicles entering a junction = Vehicles leaving a junction**

## Project Structure

- `app.py` — Streamlit web dashboard for managing junctions, roads, equations, matrices `AX = B`, solution status, and verification.
- `src/models.py` — Data models (`Junction`, `Road`, `TrafficNetwork`) and input validation.
- `src/equations.py` — Generates junction balance equations and matrix form `AX = B`.
- `src/solver.py` — Solves `AX = B` using NumPy, classifies solutions (unique, no solution, multiple solutions), checks nonnegative flow constraints, and verifies solutions against the original equations.
- `tests/` — Pytest unit and UI tests for validation, equation building, solving, and Streamlit rendering.

## Setup, Testing & Running

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
streamlit run app.py
```
