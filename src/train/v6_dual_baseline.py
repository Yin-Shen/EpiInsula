from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.config import project_root


def config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(stable_config(config), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def stable_config(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: stable_config(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list):
        return [stable_config(v) for v in value]
    return value


def append_experiment_log(
    experiment_id: str,
    config: dict[str, Any],
    seed: int,
    rho_id: float | None,
    rho_loco: float | None,
    notes: str,
) -> Path:
    path = project_root() / "results" / "logs" / "experiments.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": experiment_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash(config),
        "seed": seed,
        "rho_id": rho_id,
        "rho_loco": rho_loco,
        "notes": notes,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def main() -> None:
    raise SystemExit("Training is locked until scripts/00_sanity_check.py passes.")


if __name__ == "__main__":
    main()
