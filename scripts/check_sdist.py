"""Validate that source releases contain rebuildable code, not local caches/binaries."""
from pathlib import Path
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
                'python/sindre_bind/crypto/__init__.py', 'tests/test_crypto.py', 'src/mmgs/wrapper.cpp', 'src/mmgs/mmgpy_options.hpp', 'src/mmgs/CMakeLists.txt', 'src/mmgs/failure_paths.cmake', 'tests/test_mmgs.py',
                'src/pymcubes/bindings.cpp', 'src/pymcubes/upstream/marchingcubes.h',
                'src/pymcubes/upstream/marchingcubes.cpp', 'src/pymcubes/upstream/LICENSE',
                'python/sindre_bind/pymcubes.py', 'python/sindre_bind/_pymcubes_smoothing.py',
                'src/hunyuan_cpu/LICENSE', 'src/hunyuan_cpu/NOTICE',
                'src/hunyuan_cpu/mesh_inpaint/wrapper.cpp', 'src/hunyuan_cpu/rasterizer/wrapper.cpp',
                'python/sindre_bind/mesh_inpaint.py', 'python/sindre_bind/rasterizer.py',
                'tests/test_pymcubes.py', 'tests/test_mesh_inpaint.py', 'tests/test_rasterizer.py']
    if invalid or any(not any(n.endswith('/' + p) for n in names) for p in required):
        raise SystemExit(f'Invalid source distribution: {invalid}')
print('Source distribution is complete and contains no prebuilt binaries or caches')
