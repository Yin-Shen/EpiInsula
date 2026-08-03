"""Portable run-provenance helpers that avoid embedding host filesystem paths."""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path


def portable_cwd(root: Path) -> str:
    """Return a repository-relative cwd, or a neutral marker when outside it."""
    try:
        relative = Path.cwd().resolve().relative_to(root.resolve())
    except ValueError:
        return "<outside-repository>"
    return relative.as_posix() or "."


def portable_path(value: str | Path, root: Path) -> str:
    """Render a path without recording host-specific parent directories."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return f"<external>/{path.name}"


def portable_command(argv: list[str], root: Path) -> str:
    """Quote a command while replacing absolute host paths with portable forms."""
    rendered = []
    for index, raw in enumerate(argv):
        value = str(raw)
        if index == 0:
            rendered.append(Path(value).name)
            continue
        prefix, separator, candidate = value.partition("=")
        if separator and os.path.isabs(candidate):
            rendered.append(f"{prefix}={portable_path(candidate, root)}")
        elif os.path.isabs(value):
            rendered.append(portable_path(value, root))
        else:
            rendered.append(value)
    return shlex.join(rendered)


def git_provenance(root: Path) -> dict:
    """Return commit and dirty state when ``root`` is a Git work tree."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root,
            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            check=True, timeout=5,
        ).stdout
    except (FileNotFoundError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None,
                "git_note": "Git metadata unavailable"}
    return {"git_commit": commit, "git_dirty": bool(status.strip()),
            "git_note": None}
