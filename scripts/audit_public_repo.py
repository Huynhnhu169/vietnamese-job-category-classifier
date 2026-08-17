from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PARTS = {'.env', 'data/raw', 'data/processed', 'checkpoints', 'applications', 'private_cv', 'credentials.json', 'service-account.json'}
FORBIDDEN_SUFFIXES = {".joblib", ".pkl", ".pt", ".pth", ".bin", ".safetensors", ".pem", ".key"}
SECRET_PATTERNS = [
    re.compile(rb"sk-[A-Za-z0-9_-]{20,}"), re.compile(rb"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(rb'(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}'),
    re.compile(rb'AKIA[0-9A-Z]{16}'),
    re.compile(rb'(?i)\bBearer\s+[A-Za-z0-9._~+/-]{20,}'),
    re.compile(rb'(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?)://[^\s/:]+:[^\s/@]+@'),
    re.compile(rb'(?i)\b(?:api[_-]?key|secret|token|password)\s*[:=]\s*(?!replace|example|placeholder|set-locally|not_configured)[A-Za-z0-9._~+/-]{20,}'),
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]
MAX_TRACKED_BYTES = 10 * 1024 * 1024
SECRET_FIXTURE_ALLOWLIST = {'tests/test_public_audit.py'}


def candidate_paths(include_working_tree: bool = False) -> list[Path]:
    command = ["git", "ls-files"]
    if include_working_tree: command += ["--cached", "--others", "--exclude-standard"]
    output = subprocess.check_output(command, cwd=ROOT, text=True, encoding="utf-8")
    return sorted({ROOT / line for line in output.splitlines() if line.strip()})


def audit(paths: list[Path]) -> list[str]:
    failures = []
    for path in paths:
        if not path.is_file(): continue
        try: relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError: relative = path.name
        lowered = relative.casefold()
        if relative == '.env.example':
            data = path.read_bytes()
            if any(pattern.search(data) for pattern in SECRET_PATTERNS): failures.append(f'potential secret: {relative}')
            continue
        if any(part in lowered for part in FORBIDDEN_PARTS): failures.append(f"forbidden path: {relative}")
        if path.suffix.casefold() in FORBIDDEN_SUFFIXES: failures.append(f"forbidden artifact: {relative}")
        if path.stat().st_size > MAX_TRACKED_BYTES: failures.append(f"large file: {relative} ({path.stat().st_size} bytes)")
        data = path.read_bytes()
        if relative not in SECRET_FIXTURE_ALLOWLIST and any(pattern.search(data) for pattern in SECRET_PATTERNS): failures.append(f"potential secret: {relative}")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fail on public-repository secret/private/large-artifact risks")
    parser.add_argument("--include-working-tree", action="store_true")
    parser.add_argument('--scan-directory', type=Path)
    args = parser.parse_args(argv)
    excluded_directory_parts = {'.venv-clean', '__pycache__', '.pytest_cache', '.ruff_cache'}
    paths = sorted(path for path in args.scan_directory.rglob('*') if path.is_file() and not excluded_directory_parts.intersection(path.parts) and path.suffix != '.pyc') if args.scan_directory else candidate_paths(args.include_working_tree)
    failures = audit(paths)
    if failures: raise SystemExit("Public repository audit failed:\n- " + "\n- ".join(failures))
    print(f"Public repository audit PASS ({len(paths)} files checked)")


if __name__ == "__main__": main()
