"""检查源码发布包包含可重新构建的源码，排除缓存和预编译二进制。"""
from pathlib import Path
import os
import tarfile

archives = list(Path('dist').glob('*.tar.gz'))
if len(archives) != 1:
    raise SystemExit('Expected exactly one source distribution')
with tarfile.open(archives[0]) as archive:
    names = archive.getnames()
    invalid = [n for n in names if n.endswith(('.so', '.pyd', '.whl', '.pyc'))
               or '/.pytest_cache/' in n or '/__pycache__/' in n]
    required = ['src/optimization/gco/wrapper.cpp', 'src/optimization/gco/src/GCoptimization.h',
                'src/optimization/trws/vendor/MRFEnergy.h', 'src/optimization/trws/vendor/LICENSE.TXT',
                'src/optimization/qpbo/vendor/QPBO.h', 'src/optimization/qpbo/vendor/GPL.TXT',
                'src/optimization/srmp/wrapper.cpp', 'src/optimization/srmp/vendor/SRMP.h', 'src/optimization/srmp/vendor/COPYING.TXT',
                'src/optimization/touch_expand/wrapper.cpp', 'src/optimization/touch_expand/vendor/TouchExpand.cpp',
                'src/optimization/touch_expand/vendor/maxflow/README.TXT', 'src/optimization/region_push_relabel/wrapper.cpp',
                'src/optimization/qpbo/wrapper.cpp', 'src/optimization/lsa_tr/wrapper.cpp',
                'src/optimization/trws/wrapper.cpp', 'src/optimization/CMakeLists.txt', 'python/sindre_bind/optimization/pairwise.py', 'src/geometry/meshfix/wrapper.cpp',
                'python/sindre_bind/crypto/__init__.py', 'tests/test_crypto.py', 'src/geometry/mmgs/wrapper.cpp', 'src/geometry/mmgs/mmgpy_options.hpp', 'src/geometry/mmgs/CMakeLists.txt', 'src/geometry/mmgs/failure_paths.cmake', 'tests/test_mmgs.py',
                'src/geometry/pymcubes/bindings.cpp', 'src/geometry/pymcubes/upstream/marchingcubes.h',
                'src/geometry/pymcubes/upstream/marchingcubes.cpp', 'src/geometry/pymcubes/upstream/LICENSE',
                'python/sindre_bind/geometry/pymcubes.py', 'python/sindre_bind/geometry/_pymcubes_smoothing.py',
                'src/common/hunyuan/LICENSE', 'src/common/hunyuan/NOTICE',
                'src/geometry/mesh_inpaint/wrapper.cpp', 'src/geometry/rasterizer/wrapper.cpp',
                'python/sindre_bind/geometry/mesh_inpaint.py', 'python/sindre_bind/geometry/rasterizer.py',
                'tests/test_pymcubes.py', 'tests/test_mesh_inpaint.py', 'tests/test_rasterizer.py',
                'src/geometry/voxelize/bindings.cpp', 'src/geometry/voxelize/upstream/tribox2.h',
                'src/geometry/voxelize/LICENSE.tribox2', 'src/geometry/voxelize/UPSTREAM.md',
                'python/sindre_bind/geometry/voxelize.py', 'tests/test_voxelize.py', 'src/CMakeLists.txt', 'src/geometry/CMakeLists.txt',
                'python/sindre_bind/geometry/__init__.py', 'docs/目录结构.md']
    if os.environ.get("SINDRE_REQUIRE_CLASSICS") == "1":
        required += ["src/common/require_cxx20.hpp", "src/geometry/xatlas/core/xatlas.cpp",
                     "src/optimization/densecrf/vendor/src/densecrf.cpp",
                     "src/optimization/densecrf/vendor/include/Eigen/Core",
                     "src/geometry/instant_meshes/vendor/external/instant-meshes/src/batch.cpp",
                     "src/geometry/instant_meshes/vendor/external/oneTBB/CMakeLists.txt",
                     "src/geometry/instant_meshes/vendor/external/oneTBB/LICENSE.txt",
                     "src/geometry/instant_meshes/vendor/external/eigen/Eigen/Core",
                     "src/geometry/instant_meshes/vendor/external/eigen/COPYING.MPL2",
                     "src/optimization/lkh/vendor/SRC/LKHmain.c",
                     "src/geometry/mmgs/vendor/src/mmgs/libmmgs.c",
                     "src/geometry/mmgs/vendor/CMakeLists.txt"]
    missing = [p for p in required if not any(n.endswith('/' + p) for n in names)]
    if invalid or missing:
        raise SystemExit(f'Invalid source distribution: binaries={invalid}; missing={missing}')
print('Source distribution is complete and contains no prebuilt binaries or caches')
