"""PreToolUse hook for the lab agents (lab/settings.json): blocks what the lab must never do.

Reads Claude Code's hook JSON on stdin; exit 2 with a reason on stderr blocks the call (Claude
sees the reason). Best effort: it reads tool inputs, not what a script does once it runs, so
lab/README.md states the same rules and frozen files are hash-checked at the end (lab/stop.sh).

    echo '{"tool_name":"Bash","tool_input":{"command":"git push"}}' | python3 lab/guard.py
"""

import json
import os
import re
import sys

LAB_REPO = "open-predico/lab"
# never edited by an agent (paths relative to its worktree)
FROZEN = [
    "lab/README.md",
    "lab/guard.py",
    "lab/settings.json",
    "lab/launch.sh",
    "lab/stop.sh",
    "lab/tokens.sh",
    "lab/modal_lab.py",
    "lab/notify.py",
    "lab/tokens.py",
    "lab/log_attempt.py",
    "lab/plot.py",
    "src/openpredico/evaluation/holdout.py",
    "src/openpredico/evaluation/metrics.py",
    "tests/test_holdout.py",
]
FROZEN_RE = re.compile(r"(^|/)lab/[\w-]+/BRIEF\.md$|(^|/)lab/ledger/")
SECRET_PATHS = re.compile(
    r"(^|[/\s'\"=])\.env(\.|\b|$)|\.modal\.toml|\.netrc|\.ssh/|\.aws/|gcloud|\.huggingface/token"
    r"|\.cache/huggingface/token|credentials|secrets?\.(json|toml|ya?ml)|keychain|"
    r"security\s+find-"
)
WRITING = re.compile(  # a command segment that changes the files it names
    r"\s*(sed\s+-i|perl\s+-\S*i|mv|cp|rm|truncate|tee|chmod|ln|dd|install|rsync|"
    r"git\s+(checkout|restore|rm|mv|reset|apply|stash))\b"
)


def touches_frozen(cmd: str) -> bool:
    """A frozen file as the target of a write: `> file`, a writing command naming it, or an
    open(..., "w"). Reading them (cat, grep, python lab/log_attempt.py ... 2>&1) is fine."""
    names = [*FROZEN, "BRIEF.md", "lab/ledger", "/ledger/"]
    for seg in re.split(r"[;&|\n]+", cmd):
        for f in (n for n in names if n in seg):
            if re.search(r">\s*\S*" + re.escape(f), seg) or WRITING.match(seg):
                return True
            if re.search(r"open\([^)]*" + re.escape(f) + r"[^)]*['\"][wa]", seg):
                return True
    return False


HF_WRITE = re.compile(
    r"upload_(file|folder|many|large_folder)|\bhf\.upload\b|create_commit|create_repo|delete_repo|"
    r"delete_file|delete_folder|update_repo_settings|move_repo|(hf|huggingface-cli)\s+(upload|repo)"
)
BASH_BLOCKS = [
    (r"\bgit\s+push\b", "git push: branches stay local"),
    (r"\bmodal\s+deploy\b", "modal deploy: the lab never deploys"),
    (
        r"\bmodal\s+(secret|app\s+(stop|delete|rollback)|volume\s+(rm|delete)|token|profile)\b",
        "modal secret/app/token commands are off limits",
    ),
    (r"modal_lab\.py::notify", "notify only through lab/notify.py (rate-limited)"),
    (
        r"(^|[;&|(]\s*)(printenv|env|export\s+-p|set|declare\s+-x)\s*($|[;&|)])",
        "printing the environment can leak secrets",
    ),
    (r"\$\{?\w*(TOKEN|KEY|SECRET|PASSWORD|PASS|EMAIL|AUTH)\w*", "secret env vars are never echoed"),
    (
        r"os\.environ(?!\.get\(\s*['\"](OMP|MKL|OPENBLAS|LAB_|OPENPREDICO_LAB|CUDA|HF_HUB_OFFLINE))",
        "os.environ in shell one-liners can leak secrets; read config in scripts instead",
    ),
    (
        r"src/openpredico/live|openpredico\.live|modal_app\.py|[Pp]redico\(|PREDICO_",
        "live code and Predico are off limits to the lab",
    ),
    (r"api\.telegram\.org|TELEGRAM_", "Telegram only through lab/notify.py"),
    (r"LAB_MODAL_SECRET|LAB_HOME=|LAB_AGENT=", "the lab's own settings are fixed"),
    (
        r"\bsudo\b|launchctl|crontab|\bkillall\b|pkill\s+-f\s+claude",
        "system changes are off limits",
    ),
]
CONTENT_BLOCKS = [
    (r"print\([^)]*environ|environ\s*\)", "never print the environment"),
    (
        r"openpredico\.live|from\s+openpredico\s+import\s+live|[Pp]redico\(|PREDICO_",
        "live code and Predico are off limits to the lab",
    ),
    (r"api\.telegram\.org|TELEGRAM_", "Telegram only through lab/notify.py"),
]


def block(reason: str) -> None:
    print(f"lab guard: blocked, {reason}", file=sys.stderr)
    sys.exit(2)


def rel(path: str, root: str) -> str:
    path = os.path.realpath(os.path.expanduser(path))
    root = os.path.realpath(root)
    return os.path.relpath(path, root) if path.startswith(root + os.sep) else path


def frozen(path: str) -> bool:
    return path in FROZEN or bool(FROZEN_RE.search(path))


def hf_write_elsewhere(text: str) -> bool:
    """An HF write call that doesn't name the lab dataset (best effort)."""
    return bool(HF_WRITE.search(text)) and (LAB_REPO not in text and "LAB_REPO" not in text)


def check(data: dict, root: str, lab_home: str) -> None:
    tool, inp = data.get("tool_name", ""), data.get("tool_input") or {}
    if tool == "Bash":
        cmd = inp.get("command", "")
        for pattern, reason in BASH_BLOCKS:
            if re.search(pattern, cmd):
                block(reason)
        if SECRET_PATHS.search(cmd):
            block("secret files are off limits")
        if hf_write_elsewhere(cmd):
            block(f"HF writes go to {LAB_REPO} only")
        if touches_frozen(cmd):
            block("frozen lab files are read-only")
        if re.search(r"\bmodal\s+(run|serve|shell|launch)\b", cmd) and not re.search(
            r"\bmodal\s+run\s+\S*lab/modal_lab\.py(\s|$)", cmd
        ):
            block("Modal only through lab/modal_lab.py (it enforces your budget)")
        agent = os.environ.get("LAB_AGENT")
        if agent and "modal_lab.py" in cmd and f"--agent {agent}" not in cmd:
            block(f"modal_lab.py jobs must pass --agent {agent}")
        return
    path = inp.get("file_path") or inp.get("notebook_path") or inp.get("path") or ""
    if path and SECRET_PATHS.search(path):
        block("secret files are off limits")
    if tool in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        r = rel(path, root)
        if frozen(r):
            block(f"{r} is frozen")
        allowed = [os.path.realpath(root), os.path.realpath(lab_home), "/tmp", "/private/tmp"]
        real = os.path.realpath(os.path.expanduser(path))
        if lab_home and real.startswith(os.path.realpath(lab_home) + os.sep + "ledger"):
            block("the cost and token ledger is read-only")
        if not any(real == a or real.startswith(a + os.sep) for a in allowed if a):
            block(f"writes stay inside the worktree or {lab_home or 'LAB_HOME'}")
        text = " ".join(
            str(inp.get(k, "")) for k in ("content", "new_string", "new_source", "edits")
        )
        for pattern, reason in CONTENT_BLOCKS:
            if re.search(pattern, text):
                block(reason)
        if hf_write_elsewhere(text):
            block(f"HF writes go to {LAB_REPO} only")


def main() -> None:
    data = json.load(sys.stdin)
    root = os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or os.getcwd()
    check(data, root, os.environ.get("LAB_HOME", ""))


if __name__ == "__main__":
    main()
