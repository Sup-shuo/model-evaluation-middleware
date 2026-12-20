from __future__ import annotations

import glob
import re
import shutil
import subprocess
import time

from model_evaluation.sdk.runtime import AdapterError


def _ids():
    ids = []
    for p in glob.glob("/dev/davinci[0-9]*"):
        m = re.search(r"(\d+)$", p)
        if m:
            ids.append(m.group(1))
    return sorted(set(ids), key=int)


def probe(i, c):
    avail = _ids()
    req = [str(x) for x in i.get("requested_devices", [])]
    if not req and avail:
        req = [avail[0]]
    if not req or not set(req).issubset(set(avail)):
        raise AdapterError(
            "RESOURCE_UNAVAILABLE",
            f"requested Ascend devices unavailable: {req or 'any'}",
            retryable=True,
        )
    return {
        "schema_version": "1.0",
        "vendor": "huawei",
        "device_type": "accelerator",
        "devices": [{"id": x, "name": "Ascend NPU"} for x in req],
        "capabilities": {
            "schema_version": "1.0",
            "values": {"device.multi_device": len(req) > 1},
        },
    }


def visibility(i, c):
    ids = ",".join(str(x) for x in i.get("devices", []))
    return {
        "env_patch": {"set": {"ASCEND_RT_VISIBLE_DEVICES": ids}}
        if ids
        else {"env_patch": {}}
    }


def _query(executable: str, args: list[str], deadline: float) -> str:
    remaining = deadline - time.monotonic()
    if remaining > 0:
        try:
            return subprocess.run(
                [executable, "info", *args],
                capture_output=True,
                text=True,
                timeout=remaining,
                check=True,
            ).stdout
        except (OSError, subprocess.SubprocessError, UnicodeError):
            pass
    raise AdapterError(
        "RESOURCE_UNAVAILABLE",
        "Ascend resource query failed or timed out",
        retryable=True,
    )


_BOARD = re.compile(r"^\|\s*(\d+)\s+([\w.-]*[a-zA-Z][\w.-]*)\s*\|\s*([^\s|]+)")
_CHIP = re.compile(
    r"^\|\s*(\d+)(?:\s*\|\s*|\s+)(?:[^\s|]+:[^\s|]+|N/A)\s*\|\s*([^|]*)\|"
)
_COUNTERS = re.compile(r"(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)")


def _observations(raw: str) -> dict[str, dict]:
    # The first line describes a board. Only a single chip zero gives an
    # unambiguous mapping to the visible device on a single-chip board.
    boards: dict[str, str] = {}
    chips: dict[str, list[tuple[str, str]]] = {}
    current = None
    for line in raw.splitlines():
        line = line.strip()
        if board := _BOARD.match(line):
            current, _, health = board.groups()
            boards[current] = health if current not in boards else ""
            chips.setdefault(current, [])
        elif current is not None and (chip := _CHIP.match(line)):
            chips[current].append((chip[1], chip[2].strip()))

    if not boards:
        raise AdapterError(
            "RESOURCE_UNAVAILABLE", "Missing Ascend device table", retryable=True
        )
    result = {}
    for ident, health in boards.items():
        rows = chips[ident]
        if not health or len(rows) != 1 or rows[0][0] != "0":
            continue
        # The first pair is Memory-Usage, the second is HBM-Usage (MiB).
        match = _COUNTERS.fullmatch(rows[0][1])
        if not match:
            continue
        utilization, used, total = map(int, match.groups())
        if total > 0 and used <= total and utilization <= 100:
            result[ident] = {
                "health": health,
                "utilization_percent": utilization,
                "total_memory_mb": total,
                "used_memory_mb": used,
                "free_memory_mb": total - used,
                "memory_bytes": total * 1024**2,
            }
    return result


def _topology(raw: str, selected: set[str]) -> dict[str, dict[str, str]]:
    # npu-smi may list cards outside the container's visible device pool.
    columns = []
    result = {}
    for line in raw.splitlines():
        fields = line.split()
        if not fields or not re.fullmatch(r"NPU\d+", fields[0]):
            continue
        if len(fields) > 1 and re.fullmatch(r"NPU\d+", fields[1]):
            if columns:
                return {}
            for field in fields:
                if not re.fullmatch(r"NPU\d+", field):
                    break
                columns.append(field[3:])
            if len(set(columns)) != len(columns):
                return {}
            continue
        ident = fields[0][3:]
        if ident not in selected:
            continue
        links = fields[1 : len(columns) + 1]
        if (
            ident in result
            or len(links) != len(columns)
            or ident not in columns
            or links[columns.index(ident)] != "X"
            or links.count("X") != 1
            or any(not re.fullmatch(r"[A-Z][A-Z0-9_-]*", link) for link in links)
        ):
            return {}
        result[ident] = {
            peer: link
            for peer, link in zip(columns, links)
            # A route via a host bridge does not certify a direct device link.
            if peer != ident and peer in selected and link == "HCCS"
        }
    return result


def snapshot(i, c):
    devices = probe(i, c)["devices"]
    selected = {d["id"] for d in devices}
    if len(selected) != len(devices):
        raise AdapterError("CONFIG_INVALID", "Duplicate Ascend device IDs")
    executable = shutil.which("npu-smi")
    if not executable:
        raise AdapterError("DEPENDENCY_MISSING", "npu-smi not found")
    deadline = time.monotonic() + float(c.get("timeout_seconds", 5))
    facts = _observations(_query(executable, [], deadline))
    links = {}
    if len(selected) > 1:
        try:
            links = _topology(_query(executable, ["-t", "topo"], deadline), selected)
        except AdapterError:
            # Missing connectivity must not prevent single-device placement.
            pass
    for device in devices:
        ident = device["id"]
        device.update(facts.get(ident, {}), links=links.get(ident, {}))
    return {"vendor": "huawei", "devices": devices}


OPERATIONS = {"probe": probe, "visibility": visibility, "snapshot": snapshot}
