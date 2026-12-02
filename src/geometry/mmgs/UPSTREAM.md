# Upstream sources
- MMG v5.8.0: https://github.com/MmgTools/mmg/tree/4d8232c8aebfed877935d75d4d4a67e850962422
- mmgpy: https://github.com/kmarchais/mmgpy/tree/e0d9aed68e870268536e8f1ea7d1709ed7653b81
- Option mapping is copied and trimmed from mmgpy's src/bindings/mmgs.cpp.
  Initialization, array loading, constraints and metric calls adapt MmgMeshS;
  the public API is intentionally smaller. No meshing algorithm is rewritten.
- Build downloads the pinned official source and compiles only libmmgs_a.
  No MMG2D/MMG3D, VTK, Scotch, ELAS, PyVista, SciPy or new Python runtime dependency.
  No file API or CLI installed.
- Offline builds: provide the exact MMG checkout using
  -Ccmake.define.FETCHCONTENT_SOURCE_DIR_SINDRE_MMG=/path/to/mmg.
  Source is not yet fully vendored in this repository.
- Build-local patches remove CLI-style signal registration in libmmgs.c and the six SIG_DFL resets in the common return macro.
  GIL retained because MMG uses shared native state. This does not guarantee
  crash freedom; sanitizer and real geometry acceptance are still required.
- Original labels, UVs and other fields are not automatically transferred.
  This is not a self-intersection repair or Boolean library.

## Regression acceptance
Subprocess tests cover 18 deterministic pathological meshes (including
coincident/collinear vertices, duplicate faces, inconsistent orientation,
open boundaries and overloaded edges), 40 calls from four Python threads
(serialized native work), and a 100,352-face curved surface in release builds.
A normal Python exception is acceptable on invalid geometry; a crash,
timeout, invalid result or poisoned subsequent valid call is not.
The large case is skipped in the sanitizer job only. No clinical accuracy,
performance advantage over MeshLib, or full repair capability is claimed.

## Allocation failure safety
Real arch refinement at 512 MB exposed a segmentation fault following an adjacency table allocation failure. The local failure_paths.cmake patch propagates adaptation allocation failures immediately and avoids trying to pack or repair a partially modified native mesh. The public API discards non-success results. This is a targeted mitigation requiring regression on the original arch and ASan/UBSan; it is not a guarantee that every upstream OOM path is safe. Low-memory synthetic refinement and recovery tests cover 64/96 MB budgets. Self-intersection is a separate geometric property and is not silently repaired.

Triangle/adjacency growth is now budgeted jointly before either resize.
The original growth could consume all remaining memory for triangles and
then fail the dependent adjacency allocation, even when smaller growth
would fit. This changes allocation sizing only, not geometric algorithms.
The actual full-arch success rate must be confirmed by real-model CI.
