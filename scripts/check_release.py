"""Reject a release tag whose version differs from the package metadata."""
import os
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
version = tomllib.loads((root / 'pyproject.toml').read_text())['project']['version']
tag = os.environ['GITHUB_REF_NAME']
if tag != f'v{version}':
    raise SystemExit(f'Release tag {tag!r} must match v{version}')
