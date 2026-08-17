from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "dinhieufam/VietJobs"
DEFAULT_FILENAME = "VietJobs.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/raw/VietJobs/VietJobs.csv"
EXPECTED_SHA256 = "85862b06fda4e814fe0c1d8622f173d189c92758345f77df16d1232d0c49d477"
DEFAULT_REVISION = "ea140511b77935704e93d21c2973b72f46d48902"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_url(repo_id: str, filename: str, revision: str = "main") -> str:
    encoded_filename = "/".join(urllib.parse.quote(part, safe="") for part in filename.split("/"))
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{urllib.parse.quote(revision, safe='')}/{encoded_filename}?download=true"


def download_dataset(output: Path, repo_id: str, filename: str, revision: str,
                     expected_sha256: str, accept_license: bool, force: bool = False) -> Path:
    if not accept_license:
        raise ValueError("Review the VietJobs dataset card/licence, then pass --accept-license.")
    output = output.resolve()
    if output.exists():
        current = sha256_file(output)
        if current == expected_sha256:
            print(f"Dataset already exists and fingerprint matches: {output}")
            return output
        if not force:
            raise FileExistsError(f"Refusing to overwrite {output}; SHA-256 is {current}. Use --force only after review.")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    try:
        print(f"Downloading {dataset_url(repo_id, filename, revision)}")
        urllib.request.urlretrieve(dataset_url(repo_id, filename, revision), partial)
        actual = sha256_file(partial)
        if actual != expected_sha256:
            raise ValueError(f"Downloaded dataset fingerprint mismatch: expected={expected_sha256}, actual={actual}")
        shutil.move(str(partial), str(output))
    finally:
        if partial.exists():
            partial.unlink()
    print(f"Verified dataset: {output}\nSHA-256: {expected_sha256}")
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Download the exact VietJobs CSV used by the fixed Phase 1 manifest.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--filename", default=DEFAULT_FILENAME)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--expected-sha256", default=EXPECTED_SHA256)
    parser.add_argument("--accept-license", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        download_dataset(args.output, args.repo_id, args.filename, args.revision,
                         args.expected_sha256, args.accept_license, args.force)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
