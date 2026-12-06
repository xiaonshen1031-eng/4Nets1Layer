"""Shared validation and explicit fail-closed scientific configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


class ScientificConfigurationError(RuntimeError):
    """Raised when an unresolved scientific choice would otherwise be guessed."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


class ContractViolation(ValueError):
    """Raised when values violate a frozen mathematical/software contract."""


def require_config(config: Mapping[str, Any], keys: Sequence[str], code: str) -> None:
    missing = [key for key in keys if key not in config or config[key] is None]
    if missing:
        raise ScientificConfigurationError(code, f"missing required fields: {', '.join(missing)}")


def require_same_length(*values: Sequence[Any]) -> int:
    lengths = {len(value) for value in values}
    if len(lengths) != 1:
        raise ContractViolation(f"dimension mismatch: {sorted(lengths)}")
    return next(iter(lengths))


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    require_same_length(left, right)
    return sum(a * b for a, b in zip(left, right))


def matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    return [dot(row, vector) for row in matrix]


def add_vectors(*vectors: Sequence[float]) -> list[float]:
    if not vectors:
        return []
    require_same_length(*vectors)
    return [sum(items) for items in zip(*vectors)]


@dataclass(frozen=True)
class Provenance:
    source: str
    classification: str

    def __post_init__(self) -> None:
        if not self.source or not self.classification:
            raise ContractViolation("every scientific configuration requires provenance")
