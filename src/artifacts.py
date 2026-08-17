from __future__ import annotations

from pathlib import Path

from src.utils import load_config, project_path


def artifact_matrix(path: str = 'configs/artifacts.yaml') -> list[dict]:
    return load_config(path)['artifacts']


def readiness(mode: str, path: str = 'configs/artifacts.yaml') -> dict:
    requirement = 'required_for_demo' if mode == 'demo' else 'required_for_full'
    rows = []
    for artifact in artifact_matrix(path):
        if artifact[requirement]:
            available = project_path(artifact['path']).exists()
            rows.append({'id': artifact['id'], 'path': artifact['path'], 'available': available, 'rebuild_command': artifact['rebuild_command']})
    return {'mode': mode, 'ready': all(row['available'] for row in rows), 'artifacts': rows}
