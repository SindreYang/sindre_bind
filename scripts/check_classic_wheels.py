"""Reject incomplete distribution wheels, including missing native runtimes."""
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

def check(path):
    with ZipFile(path) as wheel:
        names = [PurePosixPath(n) for n in wheel.namelist()]
        for module in ("_densecrf", "_instant_meshes", "_lkh", "_xatlas"):
            if not any(n.parent.name == "sindre_bind" and n.name.startswith(module + ".")
                       and n.suffix in (".pyd", ".so") for n in names):
                raise SystemExit(f"{path.name}: missing native {module}")
        if not any(n.parent.name == "mmgs" and n.name.startswith("_mmgs.") and n.suffix in (".pyd", ".so") for n in names):
            raise SystemExit(f"{path.name}: missing MMGS native extension")
        # auditwheel can relocate and rename shared objects to *.libs.
        if not any(("tbb" in n.name.lower() and
                    (n.suffix.lower() == ".dll" or ".so" in n.name.lower()))
                   for n in names):
            raise SystemExit(f"{path.name}: missing bundled oneTBB runtime")
        for license_dir in ("oneTBB", "eigen", "densecrf"):
            if not any("licenses" in n.parts and license_dir in n.parts for n in names):
                raise SystemExit(f"{path.name}: missing {license_dir} notices")
        print(f"{path.name}: all four native backends and oneTBB present")

if __name__ == "__main__":
    wheels = sorted(Path(sys.argv[1]).glob("*.whl"))
    if not wheels:
        raise SystemExit("No wheels found")
    for wheel in wheels:
        check(wheel)
