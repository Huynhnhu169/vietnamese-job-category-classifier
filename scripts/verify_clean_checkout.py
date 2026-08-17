from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src.utils import project_path, write_json


def candidates() -> list[str]:
    result = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=project_path('.'), text=True, encoding='utf-8', capture_output=True, check=True)
    return sorted(name for name in set(result.stdout.splitlines()) if not name.startswith('reports/clean_checkout_'))


def source_fingerprint(files: list[str]) -> str:
    digest = hashlib.sha256()
    for name in files:
        path = project_path(name)
        if path.is_file():
            digest.update(name.encode('utf-8')); digest.update(b'\0'); digest.update(path.read_bytes())
    return digest.hexdigest()


def run(command: list[str], cwd: Path, env: dict) -> dict:
    started = datetime.now(timezone.utc)
    result = subprocess.run(command, cwd=cwd, env=env, text=True, encoding='utf-8', errors='replace', capture_output=True, check=False)
    if result.returncode:
        print(result.stdout[-4000:])
        print(result.stderr[-4000:])
    return {'command': ' '.join(command), 'exit_code': result.returncode, 'status': 'pass' if result.returncode == 0 else 'fail', 'started_utc': started.isoformat(), 'stdout_sha256': hashlib.sha256(result.stdout.encode('utf-8')).hexdigest(), 'stderr_sha256': hashlib.sha256(result.stderr.encode('utf-8')).hexdigest()}


def verify(install: bool = False) -> dict:
    files = candidates()
    with tempfile.TemporaryDirectory(prefix='vjcc-clean-') as directory:
        checkout = Path(directory)
        for name in files:
            source = project_path(name)
            if source.is_file():
                target = checkout / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        python = Path(os.sys.executable)
        commands = []
        if install:
            commands.append(run([str(python), '-m', 'venv', '.venv-clean'], checkout, os.environ.copy()))
            python = checkout / '.venv-clean' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
            commands.append(run([str(python), '-m', 'pip', 'install', '-r', 'requirements.txt'], checkout, os.environ.copy()))
        env = os.environ.copy(); env.update({'APP_MODE': 'demo', 'PYTHONUTF8': '1'})
        for command in (
            [str(python), '-m', 'scripts.demo_preflight'],
            [str(python), '-m', 'ruff', 'check', 'src', 'tests', 'scripts', 'streamlit_app.py'],
            [str(python), '-m', 'compileall', '-q', 'src', 'tests', 'scripts', 'streamlit_app.py'],
            [str(python), '-m', 'pytest', '-q'],
            [str(python), '-m', 'scripts.audit_public_repo', '--scan-directory', '.'],
        ):
            commands.append(run(command, checkout, env))
        overall = 'pass' if all(item['exit_code'] == 0 for item in commands) else 'fail'
        return {'artifact_type': 'clean_checkout_verification', 'status': overall, 'source_fingerprint': source_fingerprint(files), 'candidate_file_count': len(files), 'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'environment': {'python': platform.python_version(), 'platform': platform.platform(), 'dependency_install_performed': install}, 'commands': commands, 'excluded': ['ignored files', 'raw data', 'outputs', '.env', 'model/index caches']}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--install', action='store_true')
    parser.add_argument('--output', default='outputs/audits/clean_checkout_verification.json')
    args = parser.parse_args(argv)
    report = verify(args.install)
    write_json(args.output, report)
    print(json.dumps({'status': report['status'], 'candidate_file_count': report['candidate_file_count'], 'source_fingerprint': report['source_fingerprint']}, indent=2))
    if report['status'] != 'pass': raise SystemExit(1)


if __name__ == '__main__':
    main()
