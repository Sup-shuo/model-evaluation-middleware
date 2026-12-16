from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from model_evaluation.core.errors import ConfigError

BACKEND_CACHE_SOURCE = "backend.parameters.cache_root (overrides --cache-root)"
EVALUATOR_CACHE_SOURCE = "evaluator cache (--cache-root)"


def _claim(kind: str, identity: str, *, exclusive: bool = True) -> dict:
    return {"kind": kind, "id": identity, "exclusive": exclusive}


def _write_claims(roots: list[tuple[Path, str]]) -> list[dict]:
    # Keep every source for aliased roots. Shared ancestor conflicts need the
    # originating writable path too, since the ancestor may not be a write root.
    sources = defaultdict(list)
    resolved = set()
    for root, source in roots:
        path = root.resolve()
        resolved.add(path)
        for claimed in (path, *path.parents):
            sources[claimed].append({"root": str(path), "source": source})
    return [
        {
            **_claim("write_path", str(path), exclusive=path in resolved),
            "metadata": {"write_roots": origins},
        }
        for path, origins in sources.items()
    ]


def parallel_claims(plan: dict, *, results_root: Path, cache_root: Path) -> list[dict]:
    resolved = plan["resolved"]
    deployment = resolved["specs"]["deployment"]
    parameters = deployment.get("parameters") or {}
    roots = [
        (results_root, "results (--results-root)"),
        (cache_root, EVALUATOR_CACHE_SOURCE),
    ]
    claims = {}
    for claim in plan["resources"]:
        kind = claim["kind"]
        identity = claim["id"]
        if kind == "run_lock" or (kind, identity) == ("workspace", "run-workspace"):
            continue
        # The generated dataset claim names its source, not its write target.
        # Independent cache roots can materialize the same dataset concurrently.
        if kind == "cache_lock" and identity.startswith("dataset:"):
            continue
        if kind in {"workspace", "cache_lock"} and Path(identity).is_absolute():
            roots.append((Path(identity), kind))
            continue
        if kind == "port" and (
            len(identity) > 5
            or not identity.isascii()
            or not identity.isdecimal()
            or not 1 <= int(identity) <= 65535
            or identity != str(int(identity))
        ):
            raise ConfigError(f"invalid parallel port claim: {identity}")
        key = (kind, identity)
        if key in claims or (kind in {"device", "port"} and not claim["exclusive"]):
            raise ConfigError(f"invalid parallel resource claim: {kind} {identity}")
        claims[key] = claim

    if resolved["management_mode"] == "managed":
        device = resolved["platform"]["device"]
        expected = {f"{device['vendor']}:{row['id']}" for row in device["devices"]}
        actual = {identity for kind, identity in claims if kind == "device"}
        if not expected or expected != actual:
            raise ConfigError(
                "parallel execution requires claims for all selected devices"
            )
        endpoint = resolved["endpoint"]
        port = claims.get(("port", str(endpoint["port"])))
        if not port or port["host"] != endpoint["host"]:
            raise ConfigError(
                "parallel execution requires a claim for the managed HTTP endpoint"
            )

        for name in ("cwd", "cache_root"):
            if parameters.get(name):
                path = Path(parameters[name])
                if not path.is_absolute():
                    raise ConfigError(
                        f"parallel execution requires an absolute backend {name}"
                    )
                source = (
                    BACKEND_CACHE_SOURCE
                    if name == "cache_root"
                    else "backend.parameters.cwd"
                )
                roots.append((path, source))

    return [*claims.values(), *_write_claims(roots)]
