"""N-gram KL-divergence term used by the SGSP-MCTS reward."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from math import isfinite, log
from pathlib import Path
from typing import Mapping

from .encoding import AMINO_ACIDS, validate_sequence


class NgramKLDivergence:
    """Score a peptide against a retained 1--3-gram reference distribution.

    The implementation reproduces the study code's convention: for every
    n-gram present in the reference table, an absent query n-gram receives a
    small pseudocount; both vectors are normalized before computing
    ``D_KL(query || reference)``; scores are summed across n-gram orders.
    """

    def __init__(
        self,
        reference: Mapping[int, Mapping[str, float]],
        *,
        pseudocount: float = 1e-10,
        source_sha256: str | None = None,
    ):
        if not isfinite(pseudocount) or pseudocount <= 0.0:
            raise ValueError("pseudocount must be finite and positive")
        normalized: dict[int, dict[str, float]] = {}
        for raw_order, raw_distribution in reference.items():
            order = int(raw_order)
            if order <= 0 or not raw_distribution:
                raise ValueError("n-gram orders and distributions must be non-empty")
            distribution: dict[str, float] = {}
            for gram, raw_probability in raw_distribution.items():
                probability = float(raw_probability)
                if (
                    len(gram) != order
                    or set(gram) - set(AMINO_ACIDS)
                    or not isfinite(probability)
                    or probability <= 0.0
                ):
                    raise ValueError(f"invalid {order}-gram reference entry: {gram!r}")
                distribution[str(gram)] = probability
            total = sum(distribution.values())
            normalized[order] = {gram: value / total for gram, value in distribution.items()}
        self.reference = dict(sorted(normalized.items()))
        self.pseudocount = float(pseudocount)
        self.source_sha256 = source_sha256

    @classmethod
    def from_json(cls, path: str | Path, *, pseudocount: float = 1e-10) -> "NgramKLDivergence":
        path = Path(path)
        raw = path.read_bytes()
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("n-gram reference JSON must contain an object")
        return cls(
            {int(order): distribution for order, distribution in payload.items()},
            pseudocount=pseudocount,
            source_sha256=hashlib.sha256(raw).hexdigest(),
        )

    @property
    def version(self) -> str:
        return f"sha256:{self.source_sha256}" if self.source_sha256 else "in-memory-reference"

    def __call__(self, sequence: str) -> float:
        sequence = validate_sequence(sequence)
        total_divergence = 0.0
        for order, reference_distribution in self.reference.items():
            if len(sequence) < order:
                raise ValueError(f"sequence length must be at least n-gram order {order}")
            windows = [sequence[index : index + order] for index in range(len(sequence) - order + 1)]
            counts = Counter(windows)
            denominator = float(len(windows))
            query = [
                counts.get(gram, 0) / denominator if gram in counts else self.pseudocount
                for gram in reference_distribution
            ]
            query_total = sum(query)
            query = [value / query_total for value in query]
            reference = list(reference_distribution.values())
            total_divergence += sum(
                probability * log(probability / reference_probability)
                for probability, reference_probability in zip(query, reference)
            )
        return float(total_divergence)
