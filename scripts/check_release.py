"""检查发布标签与 Python 包版本是否一致。"""
import os
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
version = tomllib.loads(
    (root / "pyproject.toml").read_text(encoding="utf-8")
)["project"]["version"]
tag = os.environ["GITHUB_REF_NAME"]
if tag != f"v{version}":
    raise SystemExit(f"Release tag {tag!r} must match v{version}")
