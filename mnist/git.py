from __future__ import annotations

import subprocess


def _run_git(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True)


def ensure_clean_repo(force: bool) -> None:
    try:
        _run_git(["rev-parse", "--is-inside-work-tree"])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Not inside a git repository.") from exc

    status = _run_git(["status", "--porcelain"]).stdout.strip()
    if status and not force:
        raise SystemExit(
            "Working tree has uncommitted changes. Commit them or pass --force-run to proceed."
        )
