"""Data models and input validation for city traffic networks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


class ValidationError(ValueError):
    """Raised when traffic network inputs are missing or invalid."""


def _validate_non_empty_name(value: object, label: str) -> str:
    """Ensure a name is a non-empty string after stripping whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{label} must be a non-empty text string.")
    return value.strip()


def _validate_nonnegative_number(value: object, label: str) -> float:
    """Ensure a numeric count is a finite, nonnegative float (excluding booleans)."""
    if isinstance(value, bool) or value is None:
        raise ValidationError(f"{label} must be a valid nonnegative number.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{label} must be a valid nonnegative number.") from exc

    if not math.isfinite(numeric):
        raise ValidationError(f"{label} must be a finite number.")
    if numeric < 0:
        raise ValidationError(f"{label} cannot be negative (got {numeric}).")
    return numeric


@dataclass(frozen=True)
class Junction:
    """Represents a road intersection with known external incoming and outgoing counts."""

    name: str
    incoming: float = 0.0
    outgoing: float = 0.0

    def __post_init__(self) -> None:
        clean_name = _validate_non_empty_name(self.name, "Junction name")
        clean_in = _validate_nonnegative_number(
            self.incoming, f"Incoming count for junction '{clean_name}'"
        )
        clean_out = _validate_nonnegative_number(
            self.outgoing, f"Outgoing count for junction '{clean_name}'"
        )
        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "incoming", clean_in)
        object.__setattr__(self, "outgoing", clean_out)


@dataclass(frozen=True)
class Road:
    """Represents a directed road connecting two junctions with an unknown flow."""

    name: str
    from_junction: str
    to_junction: str

    def __post_init__(self) -> None:
        clean_name = _validate_non_empty_name(self.name, "Road name")
        clean_from = _validate_non_empty_name(
            self.from_junction, f"Start junction for road '{clean_name}'"
        )
        clean_to = _validate_non_empty_name(
            self.to_junction, f"End junction for road '{clean_name}'"
        )
        if clean_from == clean_to:
            raise ValidationError(
                f"Road '{clean_name}' cannot start and end at the same junction ('{clean_from}')."
            )
        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "from_junction", clean_from)
        object.__setattr__(self, "to_junction", clean_to)


@dataclass(frozen=True)
class TrafficNetwork:
    """Validated collection of junctions and directed roads."""

    junctions: tuple[Junction, ...]
    roads: tuple[Road, ...]

    @classmethod
    def create(
        cls, junctions: Iterable[Junction], roads: Iterable[Road]
    ) -> "TrafficNetwork":
        """Validate and construct a TrafficNetwork from junctions and roads."""
        if junctions is None or roads is None:
            raise ValidationError("Both junctions and roads must be provided.")

        junction_list = tuple(junctions)
        road_list = tuple(roads)

        if not junction_list:
            raise ValidationError("At least one junction is required.")
        if not road_list:
            raise ValidationError("At least one road is required.")

        seen_junctions: set[str] = set()
        for junction in junction_list:
            if not isinstance(junction, Junction):
                raise ValidationError("All junctions must be Junction instances.")
            if junction.name in seen_junctions:
                raise ValidationError(f"Duplicate junction name: '{junction.name}'.")
            seen_junctions.add(junction.name)

        seen_roads: set[str] = set()
        for road in road_list:
            if not isinstance(road, Road):
                raise ValidationError("All roads must be Road instances.")
            if road.name in seen_roads:
                raise ValidationError(f"Duplicate road name: '{road.name}'.")
            if road.from_junction not in seen_junctions:
                raise ValidationError(
                    f"Road '{road.name}' references unknown start junction '{road.from_junction}'."
                )
            if road.to_junction not in seen_junctions:
                raise ValidationError(
                    f"Road '{road.name}' references unknown end junction '{road.to_junction}'."
                )
            seen_roads.add(road.name)

        return cls(junctions=junction_list, roads=road_list)
