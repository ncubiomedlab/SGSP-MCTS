"""Manuscript-aligned peptide state and action encoding."""

from __future__ import annotations

import numpy as np

AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"


def validate_sequence(sequence: str, alphabet: str = AMINO_ACIDS) -> str:
    sequence = sequence.strip().upper()
    if not sequence:
        raise ValueError("sequence must not be empty")
    invalid = sorted(set(sequence) - set(alphabet))
    if invalid:
        raise ValueError(f"non-standard residues: {''.join(invalid)}")
    return sequence


def one_hot(sequence: str, alphabet: str = AMINO_ACIDS) -> np.ndarray:
    """Return the manuscript's 20 x L state matrix."""
    sequence = validate_sequence(sequence, alphabet)
    result = np.zeros((len(alphabet), len(sequence)), dtype=np.float32)
    for position, residue in enumerate(sequence):
        result[alphabet.index(residue), position] = 1.0
    return result


def action_index(position: int, residue: str, length: int, alphabet: str = AMINO_ACIDS) -> int:
    if not 0 <= position < length:
        raise ValueError("position outside sequence")
    if residue not in alphabet:
        raise ValueError("residue outside alphabet")
    return position * len(alphabet) + alphabet.index(residue)


def decode_action(action: int, length: int, alphabet: str = AMINO_ACIDS) -> tuple[int, str]:
    if not 0 <= action < length * len(alphabet):
        raise ValueError("action outside flattened L x 20 space")
    position, residue_index = divmod(action, len(alphabet))
    return position, alphabet[residue_index]


def apply_action(sequence: str, action: int, alphabet: str = AMINO_ACIDS) -> str:
    sequence = validate_sequence(sequence, alphabet)
    position, residue = decode_action(action, len(sequence), alphabet)
    return sequence[:position] + residue + sequence[position + 1 :]


def legal_actions(sequence: str, history: set[str] | None = None, alphabet: str = AMINO_ACIDS) -> list[int]:
    sequence = validate_sequence(sequence, alphabet)
    history = history or set()
    actions: list[int] = []
    for position, current in enumerate(sequence):
        for residue in alphabet:
            if residue == current:
                continue
            action = action_index(position, residue, len(sequence), alphabet)
            if apply_action(sequence, action, alphabet) not in history:
                actions.append(action)
    return actions

