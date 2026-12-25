"""Opt-in memory-aware placement. Only the planner can change the device set."""

from __future__ import annotations

import time

from model_evaluation.core.config.adapter_config import adapter_user_config
from model_evaluation.core.config.platform import adapter_parameters
from model_evaluation.core.errors import ConfigError, InsufficientDeviceMemoryError
from model_evaluation.core.files import atomic_json
from model_evaluation.core.placement_candidates import ranked_candidates


def placement_keys(backend) -> tuple[str, str]:
    mapping = adapter_user_config(backend).get("placement_parameters")
    if not mapping or mapping["width"] == mapping["fraction"]:
        raise ConfigError("backend does not support memory-aware placement")
    return mapping["width"], mapping["fraction"]


def _samples(client, platform, *, planning):
    # Bypass the matrix probe cache. Free memory and load are observations,
    # not stable device identities or parameters for the frozen plan.
    observations = []
    for attempt in range(2):
        if attempt:
            time.sleep(3)
        observations.append(
            client.invoke(
                "snapshot",
                {
                    "requested_devices": platform["device"]["devices"],
                    "parameters": adapter_parameters(platform, "device"),
                },
                context={"timeout_seconds": 6, "planning": planning, "offline": True},
                timeout=7,
            )
        )
    return observations


def _parameters(backend, policy, size):
    width, fraction = placement_keys(backend)
    if size not in (1, 2) or (size == 2 and "dual_fraction" not in policy):
        raise ConfigError("device count not authorized by placement policy")
    return {
        width: size,
        fraction: policy["single_fraction" if size == 1 else "dual_fraction"],
    }


def select_placement(planner, overrides, source, platform, deployment):
    policy = overrides["placement"]
    planner.schemas.validate("device_placement", policy)
    if deployment["management"]["mode"] != "managed" or planner.resources is None:
        raise ConfigError("placement requires managed devices and a resource manager")
    device = platform["device"]
    pool = device.get("devices")
    original = source.get("device", {})
    if (
        not pool
        or pool != overrides.get("platform", {}).get("device", {}).get("devices")
        or device["adapter"] != original.get("adapter")
        or not set(pool).issubset(original.get("devices", []))
    ):
        raise ConfigError("placement requires an explicit authorized device pool")
    backend = planner.registry.get("backend", deployment["backend"]["adapter"])
    if set(placement_keys(backend)).intersection(
        overrides.get("deployment", {}).get("parameters", {})
    ):
        raise ConfigError("placement conflicts with explicit backend parameters")
    client = planner.registry.get("device", device["adapter"])
    observations = _samples(client, platform, planning=True)
    for ids in ranked_candidates(pool, observations, policy):
        vendor = observations[0]["vendor"]
        if any(planner.resources.device_claimed(vendor, key) for key in ids):
            continue
        device["devices"] = ids
        deployment.setdefault("parameters", {}).update(
            _parameters(backend, policy, len(ids))
        )
        return vendor
    raise InsufficientDeviceMemoryError(
        "no unlocked, idle devices meet placement memory, health and link requirements",
        details={"pool": pool, "policy": policy},
    )


def validate_placement(plan, registry, schemas):
    overrides = plan.get("run_spec", {}).get("overrides", {})
    if "placement" not in overrides:
        return
    policy = overrides["placement"]
    schemas.validate("device_placement", policy)
    resolved = plan["resolved"]
    specs = resolved["specs"]
    if resolved["management_mode"] != "managed":
        raise ConfigError("placement requires a managed deployment")
    deployment = specs["deployment"]
    backend = registry.get("backend", deployment["backend"]["adapter"])
    device = resolved["platform"]["device"]
    ids = [row["id"] for row in device["devices"]]
    expected = _parameters(backend, policy, len(ids))
    pool = overrides.get("platform", {}).get("device", {}).get("devices", [])
    if (
        len(set(ids)) != len(ids)
        or ids != specs["platform"]["device"]["devices"]
        or not set(ids).issubset(pool)
        or any(
            deployment["parameters"].get(key) != value
            for key, value in expected.items()
        )
    ):
        raise ConfigError(
            "frozen placement disagrees with device pool or backend parameters"
        )
    endpoint = resolved["endpoint"]
    required = {("device", f"{device['vendor']}:{key}") for key in ids}
    required.add(("port", str(endpoint["port"])))
    claims = [row for row in plan["resources"] if row["kind"] in ("device", "port")]
    if (
        len(claims) != len(required)
        or {(row["kind"], row["id"]) for row in claims} != required
        or any(
            not row.get("exclusive")
            or (row["kind"] == "port" and row.get("host") != endpoint["host"])
            for row in claims
        )
    ):
        raise ConfigError(
            "placement requires exclusive claims for every device and port"
        )


def _evidence(sample, ids):
    # Keep only placement facts for the leased IDs. Device adapters may
    # expose unrelated inventory or process details in their snapshots.
    fields = (
        "id",
        "health",
        "utilization_percent",
        "total_memory_mb",
        "free_memory_mb",
        "used_memory_mb",
    )
    rows = []
    for row in sample.get("devices") or []:
        if not isinstance(row, dict) or row.get("id") not in ids:
            continue
        facts = {key: row[key] for key in fields if key in row}
        links = row.get("links")
        if isinstance(links, dict):
            facts["links"] = {key: links[key] for key in ids if key in links}
        rows.append(facts)
    return {"vendor": sample.get("vendor"), "devices": rows}


def sample_placement(registry, platform, device, policy):
    ids = platform["device"]["devices"]
    client = registry.get("device", platform["device"]["adapter"])
    samples = _samples(client, platform, planning=False)
    eligible = ids in ranked_candidates(ids, samples, policy)
    expected = {d["id"]: d["uuid"] for d in device["devices"] if d.get("uuid")}
    passed = (
        eligible
        and [row["id"] for row in device["devices"]] == ids
        and samples[0]["vendor"] == device["vendor"]
        and all(
            expected.items()
            <= {
                r["id"]: r.get("uuid")
                for r in sample["devices"]
                if isinstance(r, dict) and r.get("id") in ids
            }.items()
            for sample in samples
        )
    )
    return passed, samples


def recheck_placement(orchestrator, context):
    policy = context.plan["run_spec"]["overrides"]["placement"]
    ids = context.platform["device"]["devices"]
    passed, samples = sample_placement(
        orchestrator.registry,
        context.platform,
        context.resolved_platform["device"],
        policy,
    )
    atomic_json(
        context.run_dir / "config" / "placement.json",
        {
            "plan_id": context.plan["plan_id"],
            "devices": ids,
            "policy": {"reserve_mib": 8192, **policy},
            "samples": [_evidence(sample, ids) for sample in samples],
            "passed": passed,
        },
    )
    if not passed:
        raise InsufficientDeviceMemoryError(
            "leased devices no longer meet placement policy, replan"
        )
