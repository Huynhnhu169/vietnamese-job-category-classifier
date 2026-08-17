from __future__ import annotations

import json

from src.artifacts import readiness


def main():
    report = readiness('demo')
    if not report['ready']:
        raise SystemExit(json.dumps(report, ensure_ascii=False))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
