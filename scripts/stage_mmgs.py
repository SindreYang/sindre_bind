"""准备与 CMake 固定版本一致的 MMGS 源码。"""
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1]).resolve() / "mmg-source"
vendor = root / "src/geometry/mmgs/vendor"
if vendor.exists():
    raise FileExistsError(f"Use a clean source tree: {vendor}")
source.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(["git", "clone", "--no-checkout", "https://github.com/MmgTools/mmg.git", str(source)], check=True)
subprocess.run(["git", "checkout", "--detach", "4d8232c8aebfed877935d75d4d4a67e850962422"], cwd=source, check=True)
shutil.copytree(source, vendor, ignore=shutil.ignore_patterns(".git", ".github"))
