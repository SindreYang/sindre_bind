"""检查正式 wheel 包含分类原生扩展、动态依赖及许可。"""
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

def check(path):
    """检查单个 wheel 内容，缺失时终止。

    Args:
        path: wheel 文件路径。
    """
    with ZipFile(path) as wheel:
        names = [PurePosixPath(n) for n in wheel.namelist()]
        for group, module in (("optimization", "_densecrf"), ("optimization", "_lkh"),
                              ("geometry", "_instant_meshes"), ("geometry", "_xatlas"),
                              ("geometry", "_libvoxelize"), ("geometry", "_pymcubes"),
                              ("geometry", "_mesh_inpaint"), ("geometry", "_rasterizer")):
            if not any(n.parent.as_posix() == "sindre_bind/" + group and n.name.startswith(module + ".")
                       and n.suffix in (".pyd", ".so") for n in names):
                raise SystemExit(f"{path.name}: missing native {module}")
        if not any(n.parent.name == "mmgs" and n.name.startswith("_mmgs.") and n.suffix in (".pyd", ".so") for n in names):
            raise SystemExit(f"{path.name}: missing MMGS native extension")
        # auditwheel can relocate and rename shared objects to *.libs.
        if not any(("tbb" in n.name.lower() and
                    (n.suffix.lower() == ".dll" or ".so" in n.name.lower()))
                   for n in names):
            raise SystemExit(f"{path.name}: missing bundled oneTBB runtime")
        if path.name.endswith("-win_amd64.whl"):
            if not any(n.as_posix() == "sindre_bind/geometry/sindre_tbb_2023_2_0.dll" for n in names):
                raise SystemExit(f"{path.name}: missing package-private oneTBB DLL")
            if any(n.name.lower() == "tbb12.dll" for n in names):
                raise SystemExit(f"{path.name}: unexpected generic oneTBB DLL")
        for license_dir in ("oneTBB", "eigen", "densecrf", "libvoxelize", "hunyuan3d"):
            if not any("licenses" in n.parts and license_dir in n.parts for n in names):
                raise SystemExit(f"{path.name}: missing {license_dir} notices")
        print(f"{path.name}: required classified backends and oneTBB present")

if __name__ == "__main__":
    wheels = sorted(Path(sys.argv[1]).glob("*.whl"))
    if not wheels:
        raise SystemExit("No wheels found")
    for wheel in wheels:
        check(wheel)
