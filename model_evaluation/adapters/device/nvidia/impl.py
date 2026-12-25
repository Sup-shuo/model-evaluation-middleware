from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess

from model_evaluation.sdk.runtime import AdapterError


def _query(args, timeout):
    exe = shutil.which("nvidia-smi")
    if not exe:
        raise AdapterError("DEPENDENCY_MISSING", "nvidia-smi not found")
    try:
        p = subprocess.run(
            [exe, *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise AdapterError(
            "RESOURCE_UNAVAILABLE", "nvidia-smi timed out", retryable=True
        ) from e
    if p.returncode:
        raise AdapterError(
            "RESOURCE_UNAVAILABLE",
            f"nvidia-smi failed: {p.stderr.strip()}",
            retryable=True,
        )
    return p.stdout


def _links(output):
    lines = re.sub(r"\x1b\[[0-9;]*m", "", output).splitlines()
    rows = [line.split() for line in lines if line.strip()]
    if not rows:
        return {}
    cols = [
        (i, key[3:]) for i, key in enumerate(rows[0], 1) if re.fullmatch(r"GPU\d+", key)
    ]
    return {
        row[0][3:]: {key: row[i] for i, key in cols if i < len(row)}
        for row in rows[1:]
        if re.fullmatch(r"GPU\d+", row[0])
    }


def _rows(timeout=2.0, *, live=False):
    fields = "index,name,memory.total,uuid"
    if live:
        fields += ",memory.free,memory.used,utilization.gpu,ecc.errors.uncorrected.volatile.total"
    raw = _query(["--query-gpu=" + fields, "--format=csv,noheader,nounits"], timeout)
    return [r for r in csv.reader(io.StringIO(raw)) if r]


def probe(i, c):
    requested = [str(x) for x in i.get("requested_devices", [])]
    rows = _rows(
        float(c.get("timeout_seconds", 2)),
        live=c.get("execution_revalidation") or c.get("live_snapshot"),
    )
    if not requested and rows:
        requested = [str(rows[0][0]).strip()]
    devices = []
    for r in rows:
        idx, name, mem, uuid = (x.strip() for x in r[:4])
        if requested and idx not in requested:
            continue
        devices.append(
            {
                "id": idx,
                "name": name,
                "memory_bytes": int(float(mem) * 1024 * 1024),
                "uuid": uuid,
            }
        )
        if len(r) >= 8:
            free, used, load, ecc = (s.strip() for s in r[4:8])
            devices[-1].update(
                total_memory_mb=int(float(mem)),
                free_memory_mb=int(free) if free.isdecimal() else None,
                used_memory_mb=int(used) if used.isdecimal() else None,
                utilization_percent=int(load) if load.isdecimal() else None,
                health="OK"
                if ecc == "0"
                else "UNKNOWN"
                if not ecc.isdecimal()
                else "ERROR",
            )
    if requested and (
        {d["id"] for d in devices} != set(requested) or len(devices) != len(requested)
    ):
        raise AdapterError(
            "RESOURCE_UNAVAILABLE", f"requested NVIDIA devices unavailable: {requested}"
        )
    return {
        "schema_version": "1.0",
        "vendor": "nvidia",
        "device_type": "accelerator",
        "devices": devices,
        "capabilities": {
            "schema_version": "1.0",
            "values": {"device.multi_device": len(devices) > 1},
        },
    }


def visibility(i, c):
    ids = [str(x) for x in i.get("devices", [])]
    return {
        "env_patch": {"set": {"CUDA_VISIBLE_DEVICES": ",".join(ids)}}
        if ids
        else {"env_patch": {}}
    }


def snapshot(i, c):
    devices = probe(i, {**c, "live_snapshot": True})["devices"]
    if len(devices) > 1:
        try:
            links = _links(_query(["topo", "-m"], float(c.get("timeout_seconds", 2))))
        except AdapterError:
            links = {}  # No dual-device placement without verified bidirectional links.
        for row in devices:
            row["links"] = links.get(row["id"], {})
    return {"vendor": "nvidia", "devices": devices}


OPERATIONS = {"probe": probe, "visibility": visibility, "snapshot": snapshot}
