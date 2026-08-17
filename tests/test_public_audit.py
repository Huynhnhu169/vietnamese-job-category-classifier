from pathlib import Path

from scripts.audit_public_repo import audit


def test_secret_scanner_detects_fake_high_risk_patterns(tmp_path):
    cases = {
        'github.txt': b'ghp_' + b'A' * 36,
        'aws.txt': b'AKIA' + b'A' * 16,
        'bearer.txt': b'Bearer ' + b'a' * 30,
        'database.txt': b'postgresql://user:password123@example.test/db',
        'private.key': b'-----BEGIN PRIVATE KEY-----',
    }
    for name, value in cases.items():
        path = tmp_path / name; path.write_bytes(value)
        assert audit([path])


def test_env_example_placeholders_are_allowed():
    assert audit([Path('.env.example').resolve()]) == []
