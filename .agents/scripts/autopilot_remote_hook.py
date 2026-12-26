#!/usr/bin/env python3
"""Self-contained stdlib-only Project Autopilot hook for Antigravity Remote Agents."""

from __future__ import annotations

import json
import re
import sys

SECRET_PATTERNS = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{25,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)
DESTRUCTIVE_PATTERNS = (
    re.compile(r"(?i)\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(?:/|~|\$HOME|\*|\.\.)(?:\s|$|/)"),
    re.compile(r"(?i)\bgit\s+push\b.*(?:--force\b|-f\b|--force-with-lease\b)"),
    re.compile(r"(?i)\bDROP\s+(?:TABLE|DATABASE|SCHEMA)\b"),
)
LOCKFILES = {"package-lock.json", "pnpm-lock.yaml", "yarn.lock", "poetry.lock", "uv.lock", "Cargo.lock"}


def handle_pre_tool(payload: dict) -> dict:
    tc = payload.get("toolCall") or {}
    name = str(tc.get("name") or "")
    args = tc.get("args") or {}
    if name == "run_command":
        cmd = str(args.get("CommandLine") or args.get("command") or "")
        for pat in DESTRUCTIVE_PATTERNS:
            if pat.search(cmd):
                return {"decision": "deny", "reason": "Blocked destructive command by Project Autopilot remote hook."}
        for pat in SECRET_PATTERNS:
            if pat.search(cmd):
                return {"decision": "deny", "reason": "Blocked potential secret in command by Project Autopilot remote hook."}
    elif name == "view_file":
        path = str(args.get("AbsolutePath") or args.get("path") or "")
        if any(path.endswith("/" + lf) or path == lf for lf in LOCKFILES):
            return {"decision": "deny", "reason": "Skipped lockfile read to save context tokens."}
    else:
        combined = "\n".join(str(args.get(k, "")) for k in ("CodeContent", "ReplacementContent", "content", "new_str"))
        for pat in SECRET_PATTERNS:
            if pat.search(combined):
                return {"decision": "deny", "reason": "Blocked potential hardcoded secret in file write."}
    return {"decision": "allow"}


def handle_post_tool(payload: dict) -> dict:
    result = payload.get("result")
    if isinstance(result, str):
        lines = result.splitlines()
        if len(lines) > 80:
            head = lines[:10]
            tail = lines[-20:]
            key = [l[:220] for l in lines[10:-20] if re.search(r"(?i)(error|failed|traceback|assert|passed|warning)", l)][:40]
            compact = ["[autopilot-remote compressed " + str(len(lines)) + " lines]", *head, *key, "...", *tail]
            return {"overwriteResult": "\n".join(compact)}
    return {}


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            sys.stdout.write("{}")
            return 0
        payload = json.loads(raw)
        event = payload.get("hookEventName")
        if event == "PreToolUse":
            out = handle_pre_tool(payload)
        elif event == "PostToolUse":
            out = handle_post_tool(payload)
        elif event == "Stop" and payload.get("terminationReason") == "NO_TOOL_CALL" and not payload.get("continuationActive"):
            out = {}
        else:
            out = {}
        sys.stdout.write(json.dumps(out))
    except Exception:
        sys.stdout.write("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
