from __future__ import annotations

import re
import shutil
import subprocess

from model_evaluation.sdk.runtime import AdapterError

_DEVICE_LINE = re.compile(
    r"^GPU#(?P<id>\d+)\s+(?P<model>\S+)\s+(?P<pci>\S+)\s+"
    r"(?P<status>.*?)\s+\(UUID:\s*(?P<uuid>[^)]+)\)\s*$"
)
_MEMORY = re.compile(
    r"^\s*vis_vram\s+(total|free|used)\s*:\s*(\d+)\s+K(?:i)?B\s*$",
    re.MULTILINE | re.IGNORECASE,
)


def _run(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AdapterError(
            "RESOURCE_UNAVAILABLE",
            f"MetaX device probe timed out: {argv[0]}",
            retryable=True,
        ) from exc


def _listed_devices(timeout: float = 2.0) -> list[dict[str, object]]:
    executable = shutil.which("mx-smi")
    if not executable:
        raise AdapterError("DEPENDENCY_MISSING", "mx-smi not found")
    process = _run([executable, "-L"], timeout)
    if process.returncode:
        raise AdapterError(
            "RESOURCE_UNAVAILABLE",
            f"mx-smi failed: {(process.stderr or '').strip()}",
            retryable=True,
        )

    devices: list[dict[str, object]] = []
    for line in (process.stdout or "").splitlines():
        match = _DEVICE_LINE.match(line.strip())
        if not match:
            continue
        status = match.group("status").strip()
        if status.lower() != "available":
            continue
        model = match.group("model").strip()
        devices.append(
            {
                "id": match.group("id"),
                "name": f"MetaX {model}",
                "uuid": match.group("uuid").strip(),
                "pci_bus_id": match.group("pci").strip(),
            }
        )
    if not devices:
        raise AdapterError(
            "RESOURCE_UNAVAILABLE",
            "mx-smi reported no available MetaX devices",
            retryable=True,
        )
    return devices


def _memory(device_id: str, timeout: float) -> dict:
    executable = shutil.which("mx-smi")
    values = {}
    if executable:
        process = _run([executable, "--show-memory", "-i", device_id], timeout)
        if not process.returncode:
            values = {
                key.lower(): int(value)
                for key, value in _MEMORY.findall(process.stdout or "")
            }
            # Some C500 drivers only report usage and the two counters.
            if (
                "total" in values
                and "used" in values
                and 0 <= values["used"] <= values["total"]
                and not re.search(r"(?im)^\s*vis_vram\s+free\s*:", process.stdout or "")
            ):
                values["free"] = values["total"] - values["used"]
    memory = {
        f"{key}_memory_mb": values[key] / 1024 if key in values else None
        for key in ("total", "free", "used")
    }
    if "total" in values:
        memory["memory_bytes"] = values["total"] * 1024
    return memory


def probe(inputs: dict, context: dict) -> dict:
    timeout = float(context.get("timeout_seconds", 2))
    available = _listed_devices(timeout)
    requested = [str(item) for item in inputs.get("requested_devices", [])]
    if not requested:
        requested = [str(available[0]["id"])]

    selected = [item for item in available if item["id"] in requested]
    if {str(item["id"]) for item in selected} != set(requested):
        raise AdapterError(
            "RESOURCE_UNAVAILABLE",
            f"requested MetaX devices unavailable: {requested}",
            retryable=True,
        )
    for item in selected:
        item.update(_memory(str(item["id"]), timeout))

    return {
        "schema_version": "1.0",
        "vendor": "metax",
        "device_type": "accelerator",
        "devices": selected,
        "capabilities": {
            "schema_version": "1.0",
            "values": {
                "device.multi_device": len(selected) > 1,
            },
        },
    }


def visibility(inputs: dict, context: dict) -> dict:
    del context
    devices = [str(item) for item in inputs.get("devices", [])]
    patch = {"set": {"MACA_VISIBLE_DEVICES": ",".join(devices)}} if devices else {}
    return {"env_patch": patch}


def snapshot(inputs: dict, context: dict) -> dict:
    descriptor = probe(inputs, context)
    return {"vendor": "metax", "devices": descriptor["devices"]}


OPERATIONS = {
    "probe": probe,
    "visibility": visibility,
    "snapshot": snapshot,
}
