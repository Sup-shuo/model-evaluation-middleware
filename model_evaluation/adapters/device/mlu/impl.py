from __future__ import annotations

import glob
import re
import shutil
import subprocess

from model_evaluation.sdk.runtime import AdapterError


def _ids_from_nodes(nodes):
    # Cambricon containers expose several device-node families.  Only
    # cambricon_devN is an addressable compute device; cambricon_ipcmN,
    # cambricon_ctl and cambricon_gdr are helper/control nodes.
    ids = set()
    for node in nodes:
        m = re.fullmatch(r"/dev/cambricon_dev(\d+)", str(node))
        if m:
            ids.add(m.group(1))
    return sorted(ids, key=int)


def _ids(timeout=2.0):
    ids = _ids_from_nodes(glob.glob("/dev/cambricon*"))
    if ids:
        return ids
    exe = shutil.which("cnmon")
    if exe:
        try:
            p = subprocess.run(
                [exe],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
            if p.returncode == 0:
                raise AdapterError(
                    "RESOURCE_UNAVAILABLE",
                    "cnmon is available but stable MLU device IDs could not be derived from /dev nodes; refusing to invent device 0",
                )
        except subprocess.TimeoutExpired:
            pass
    raise AdapterError(
        "RESOURCE_UNAVAILABLE", "no Cambricon MLU device detected", retryable=True
    )


def probe(i, c):
    avail = _ids(float(c.get("timeout_seconds", 2)))
    req = [str(x) for x in i.get("requested_devices", [])]
    if not req and avail:
        req = [avail[0]]
    if not set(req).issubset(set(avail)):
        raise AdapterError(
            "RESOURCE_UNAVAILABLE", f"requested MLU devices unavailable: {req}"
        )
    return {
        "schema_version": "1.0",
        "vendor": "cambricon",
        "device_type": "accelerator",
        "devices": [{"id": x, "name": "Cambricon MLU"} for x in req],
        "capabilities": {
            "schema_version": "1.0",
            "values": {"device.multi_device": len(req) > 1},
        },
    }


def visibility(i, c):
    ids = [str(x) for x in i.get("devices", [])]
    return {
        "env_patch": {"set": {"MLU_VISIBLE_DEVICES": ",".join(ids)}}
        if ids
        else {"env_patch": {}}
    }


def _reading(value, unit=""):
    match = re.fullmatch(r"([0-9]{1,12})\s*" + unit, value)
    if not match:
        raise ValueError
    return int(match[1])


def _utilization(load):
    # A rounded average alone does not establish that every core is idle.
    peak = max(
        _reading(load[name], "%")
        for name in ("MLU Average", "Tensor Average", "MLU Activity")
    )
    cores = 0
    for name, value in load.items():
        if group := re.fullmatch(r"MLU ([0-9]+)-([0-9]+)", name):
            start, end = map(int, group.groups())
            if start != cores or end < start or not value.endswith("%"):
                raise ValueError
            readings = [_reading(n.strip()) for n in value[:-1].split("%")]
            if len(readings) != end - start + 1:
                raise ValueError
            peak = max(peak, *readings)
            cores += len(readings)
        elif name.startswith(("Image Codec ", "Video Decoder ")):
            peak = max(peak, _reading(value, "%"))
    busy = _reading(load["busy"])
    if (
        not cores
        or cores != busy + _reading(load["idle"])
        or peak > 100
        or (peak == 0 and busy)
    ):
        raise ValueError
    return peak


def _measurement(block):
    sections = {}
    section = None
    for line in block:
        field, sep, value = line.strip().partition(":")
        if not sep:
            section = (
                field
                if field in ("Health State", "Utilization", "Physical Memory Usage")
                else None
            )
            if section:
                if section in sections:
                    return {}
                sections[section] = {}
        elif section:
            key = field.strip()
            if key in sections[section]:
                return {}
            sections[section][key] = value.strip()

    try:
        health = sections["Health State"]
        if health["Device"] != "Good" or health["Driver"] != "Running":
            return {}
        # Virtual and system memory expose similarly named counters. Only the
        # physical Free reading already accounts for the driver's reservation.
        memory = sections["Physical Memory Usage"]
        total, used, reserved, free = (
            _reading(memory[name], "MiB")
            for name in ("Total", "Used", "Reserved", "Free")
        )
        if not total or total != used + reserved + free:
            return {}
        utilization = _utilization(sections["Utilization"])
    except (KeyError, ValueError):
        return {}
    return {
        "health": "OK",
        "utilization_percent": utilization,
        "total_memory_mb": total,
        "used_memory_mb": used,
        "free_memory_mb": free,
        "memory_bytes": total * 1024**2,
    }


def _observations(raw):
    cards = {}
    for block in re.split(r"(?m)^Card[ \t]+", raw)[1:]:
        ident, _, body = block.partition("\n")
        ident = ident.strip()
        if re.fullmatch(r"[0-9]+", ident):
            cards[ident] = {} if ident in cards else _measurement(body.splitlines())
    return cards


def snapshot(i, c):
    devices = probe(i, c)["devices"]
    ids = [row["id"] for row in devices]
    if len(ids) != len(set(ids)):
        raise AdapterError("CONFIG_INVALID", "Duplicate MLU device IDs")
    executable = shutil.which("cnmon")
    if not executable:
        raise AdapterError("DEPENDENCY_MISSING", "cnmon not found")
    try:
        result = subprocess.run(
            [executable, "info", "-c", ",".join(ids), "-m", "-u"],
            capture_output=True,
            text=True,
            timeout=float(c.get("timeout_seconds", 5)),
            check=True,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise AdapterError(
            "RESOURCE_UNAVAILABLE",
            "MLU resource query failed or timed out",
            retryable=True,
        ) from None
    cards = _observations(result.stdout)
    if not cards.keys() & set(ids):
        raise AdapterError(
            "RESOURCE_UNAVAILABLE", "Missing MLU device table", retryable=True
        )
    for device in devices:
        # cnmon reorders cards. Its topology matrix alone cannot certify that
        # the physical ports serving a particular pair are operational.
        device.update(cards.get(device["id"], {}), links={})
    return {"vendor": "cambricon", "devices": devices}


OPERATIONS = {"probe": probe, "visibility": visibility, "snapshot": snapshot}
