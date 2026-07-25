from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from epiinsula.config import project_root


def log_progress(message: str) -> Path:
    path = project_root() / "reports" / "phase_1_progress.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{stamp} | {message}\n")
    return path
