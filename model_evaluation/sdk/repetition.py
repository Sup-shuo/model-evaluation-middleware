"""Exact suffix diagnostics for generated text and token sequences."""

from typing import NamedTuple


class PeriodicTail(NamedTuple):
    start: int
    period: int
    length: int


def periodic_tail(sequence, *, min_length=512):
    """Longest exact suffix spanning at least three cycles, in input units.

    A suffix may start partway through a cycle. For each prefix of the
    reversed input, subtract its longest proper border to get the shortest
    period. The KMP prefix function makes this linear even for long periods.
    """
    if len(sequence) < max(3, min_length):
        return None
    reverse = sequence[::-1]
    borders = [0] * len(reverse)
    match = 0
    best = None
    for i in range(1, len(reverse)):
        while match and reverse[i] != reverse[match]:
            match = borders[match - 1]
        if reverse[i] == reverse[match]:
            match += 1
        borders[i] = match
        size = i + 1
        period = size - match
        if size >= min_length and size >= 3 * period:
            best = size, period
    if best is None:
        return None
    size, period = best
    return PeriodicTail(len(sequence) - size, period, size)


def repeated_tail(content):
    """Report three consecutive copies of an 8–2048 character suffix.

    Use the raw completion so an unfinished <think> is still diagnosable.
    Check each structured content block separately.
    """
    if isinstance(content, list):
        return any(repeated_tail(part[part["type"]]) for part in content)
    for width in range(8, min(2048, len(content) // 3) + 1):
        if content[-1] != content[-width - 1]:
            continue
        if content.endswith(content[-width:] * 3):
            return True
    return False
