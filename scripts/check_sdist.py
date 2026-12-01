"""Validate that source releases contain rebuildable code, not local caches/binaries."""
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
                'src/optimization/trws/wrapper.cpp', 'src/optimization/CMakeLists.txt', 'python/sindre_bind/optimization/pairwise.py', 'src/meshfix/wrapper.cpp',
                'python/sindre_bind/crypto/__init__.py', 'tests/test_crypto.py', 'src/mmgs/wrapper.cpp', 'src/mmgs/mmgpy_options.hpp', 'src/mmgs/CMakeLists.txt', 'src/mmgs/failure_paths.cmake', 'tests/test_mmgs.py']
    if os.environ.get("SINDRE_REQUIRE_CLASSICS") == "1":
        required += ["src/require_cxx20.hpp", "src/xatlas/core/xatlas.cpp",
                     "src/densecrf/vendor/src/densecrf.cpp",
                     "src/densecrf/vendor/include/Eigen/Core",
                     "src/instant_meshes/vendor/external/instant-meshes/src/batch.cpp",
                     "src/instant_meshes/vendor/external/oneTBB/CMakeLists.txt",
                     "src/instant_meshes/vendor/external/oneTBB/LICENSE.txt",
                     "src/instant_meshes/vendor/external/eigen/Eigen/Core",
                     "src/instant_meshes/vendor/external/eigen/COPYING.MPL2",
                     "src/lkh/vendor/SRC/LKHmain.c",
                     "src/mmgs/vendor/src/mmgs/libmmgs.c",
                     "src/mmgs/vendor/CMakeLists.txt"]
    missing = [p for p in required if not any(n.endswith('/' + p) for n in names)]
    if invalid or missing:
        raise SystemExit(f'Invalid source distribution: binaries={invalid}; missing={missing}')
print('Source distribution is complete and contains no prebuilt binaries or caches')
