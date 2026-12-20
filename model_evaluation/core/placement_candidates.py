"""Rank device placements using only the supplied observations."""

from fractions import Fraction
from itertools import combinations
from math import ceil


def _eligible(row):
    total = row.get("total_memory_mb")
    free = row.get("free_memory_mb")
    used = row.get("used_memory_mb")
    load = row.get("utilization_percent")
    return (
        row.get("health") == "OK"
        and type(load) in (int, float)
        and load == 0
        and all(type(n) is int for n in (total, free, used))
        and total > 0
        and free >= 0
        and used >= 0
        and free + used <= total
    )


def _index(devices, pool):
    """An ambiguous observation disqualifies that ID for the entire frame."""
    rows = {}
    seen = set()
    for row in devices:
        if not isinstance(row, dict):
            continue
        key = row.get("id")
        if not isinstance(key, str) or key not in pool:
            continue
        if key in seen:
            rows.pop(key, None)
        elif _eligible(row):
            rows[key] = row
        seen.add(key)
    return rows


def _linked(frame, left, right, required):
    for source, target in ((left, right), (right, left)):
        links = frame[source].get("links")
        if not isinstance(links, dict) or links.get(target) != required:
            return False
    return True


def ranked_candidates(
    pool: list[str], snapshots: list[dict], policy: dict
) -> list[list[str]]:
    """Prefer singles, then rank each width by its worst per-device headroom."""
    ids = dict.fromkeys(i for i in pool if isinstance(i, str) and i.strip())
    if not snapshots or not ids:
        return []
    frames = []
    vendor = None
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            return []
        current = snapshot.get("vendor")
        devices = snapshot.get("devices")
        if (
            not isinstance(current, str)
            or not current.strip()
            or (frames and current != vendor)
            or not isinstance(devices, list)
        ):
            return []
        vendor = current
        frames.append(_index(devices, ids))

    capacity = {}
    free = {}
    for key in ids:
        if not all(key in frame for frame in frames):
            continue
        totals = {frame[key]["total_memory_mb"] for frame in frames}
        if len(totals) == 1:
            capacity[key] = totals.pop()
            free[key] = min(frame[key]["free_memory_mb"] for frame in frames)

    reserve = policy.get("reserve_mib", 8192)
    if type(reserve) is not int or reserve < 0:
        return []
    result = []
    for width, field in ((1, "single_fraction"), (2, "dual_fraction")):
        if width == 2 and field not in policy:
            break
        fraction = policy.get(field)
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            return []
        link = policy.get("required_link")
        if width == 2 and (not isinstance(link, str) or not link.strip()):
            return []
        # Preserve decimal boundaries, e.g. 0.07 * 100 must require exactly 7 MiB.
        ratio = Fraction(str(fraction))
        margins = {
            key: free[key] - ceil(total * ratio) - reserve
            for key, total in capacity.items()
        }
        fits = [key for key, margin in margins.items() if margin >= 0]
        ranked = []
        for group in combinations(fits, width):
            if width == 2:
                left, right = group
                if capacity[left] != capacity[right] or not all(
                    _linked(frame, left, right, link) for frame in frames
                ):
                    continue
            ranked.append((min(margins[key] for key in group), list(group)))
        ranked.sort(key=lambda item: item[0], reverse=True)
        result.extend(group for _, group in ranked)
    return result
