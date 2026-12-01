# CPU geometry kernels (integration stage)
No CUDA, PyTorch, OpenGL, or mandatory SciPy. Independent native targets.
## PyMCubes
Source: https://github.com/pmneila/PyMCubes/tree/master/mcubes/src
Original blob identities: marchingcubes.h 10b44a627d48a4a0b1ba616eb2b25b7fa1bc7108; marchingcubes.cpp 18deeb133ac7d698a2a00490bc02106d30c462f8; LICENSE 2c38bd94dfb2d67bea1146d596cd0f0e64f089e6.
Local changes: size_t cache arithmetic and finite interpolation for extreme values; pybind11 NumPy boundary. The algorithm and lookup tables are upstream. The validated snapshot intentionally prevents cross-call mutation from corrupting edge reuse; float32 input stays float32. Classic MC has ambiguous topology and is not a mesh repair method.
## Remaining stages
- Mesh Inpaint Processor: port upstream CPU algorithms, validate shape/strides/index/UV before access, preserve known samples, bounded propagation, channel-generic storage, disconnected masks and deterministic seam handling. Native UV-corner propagation is not complete 2D image inpainting.
- Custom Rasterizer: use upstream CPU barycentric rasterizer, remove torch dependencies, handle degenerate triangles and clipping, safe pixel bounds, explicit depth and tie convention, perspective-correct interpolation. Reject unsupported near-plane intersections until clipping is implemented. No GPU or OpenGL.
- Require correctness/reference comparisons, subprocess malformed-input cases, Clang ASan/UBSan, Windows/Linux wheel checks and measured wall time / peak memory. Benchmarks should include 128^3 and 256^3 scalar volumes, 100k/1M vertex mesh propagation, and 512/1024/2048 raster images. Compare upstream output where semantics match; do not claim speedup without measurements.
