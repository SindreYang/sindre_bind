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
- Build-local patch removes CLI-style signal handlers in libmmgs.c.
  GIL retained because MMG uses shared native state. This does not guarantee
  crash freedom; sanitizer and real geometry acceptance are still required.
- Original labels, UVs and other fields are not automatically transferred.
  This is not a self-intersection repair or Boolean library.
