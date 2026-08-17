from __future__ import annotations

import json
import sys
import sys
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: str = "configs/default.yaml") -> dict:
    with project_path(config_path).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def ensure_parent(path: str | Path) -> Path:
    resolved = project_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def write_json(path: str | Path, data: dict) -> None:
    target = ensure_parent(path)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def console_json(data: object, prefix: str = '', indent: int | None = None) -> None:
    """Write JSON safely even when the Windows console uses a legacy code page."""
    rendered = prefix + json.dumps(data, ensure_ascii=False, indent=indent) + '\n'
    encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
    if hasattr(sys.stdout, 'buffer'):
        sys.stdout.buffer.write(rendered.encode(encoding, errors='backslashreplace'))
        sys.stdout.buffer.flush()
    else:
        sys.stdout.write(rendered.encode(encoding, errors='backslashreplace').decode(encoding))


def console_json(data: object, prefix: str = '', indent: int | None = None) -> None:
    """Write JSON safely even when the Windows console uses a legacy code page."""
    rendered = prefix + json.dumps(data, ensure_ascii=False, indent=indent) + '\n'
    encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
    if hasattr(sys.stdout, 'buffer'):
        sys.stdout.buffer.write(rendered.encode(encoding, errors='backslashreplace'))
        sys.stdout.buffer.flush()
    else:
        sys.stdout.write(rendered.encode(encoding, errors='backslashreplace').decode(encoding))
