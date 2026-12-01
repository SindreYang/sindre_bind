# CPU geometry kernels (integration stage)
No CUDA, PyTorch, OpenGL, or mandatory SciPy. Independent native targets.
## PyMCubes
Source: https://github.com/pmneila/PyMCubes/tree/master/mcubes/src
Original blob identities: marchingcubes.h 10b44a627d48a4a0b1ba616eb2b25b7fa1bc7108; marchingcubes.cpp 18deeb133ac7d698a2a00490bc02106d30c462f8; LICENSE 2c38bd94dfb2d67bea1146d596cd0f0e64f089e6.
Local changes: size_t cache arithmetic and finite interpolation for extreme values; pybind11 NumPy boundary. The algorithm and lookup tables are upstream. The validated snapshot intentionally prevents cross-call mutation from corrupting edge reuse; float32 input stays float32. Classic MC has ambiguous topology and is not a mesh repair method.
## Mesh Inpaint Processor
Source: https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/hy3dpaint/DifferentiableRenderer/mesh_inpaint_processor.cpp
The research port retains inverse squared distance weights and layer-synchronous forward propagation, changes adjacency to undirected/deduplicated CSR and uses contiguous float32 attributes with float64 accumulation. Optional bounded Jacobi smoothing differs from upstream in-place smoothing. Original samples are fixed. Status 0 unresolved, 1 known, 2 propagated; unseeded components remain unresolved. UV output fills missing corner texels only; remaining image holes are not silently filled. Texture mask is binary 0/255. Separate UV and vertex indices supported.
## Custom Rasterizer CPU
Source: https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/tree/main/hy3dpaint/custom_rasterizer
The port retains signed-area barycentric coverage and perspective correction. Replaces integer depth packing with floating-point depth, clips pixel bounds before integer conversion, precomputes projected faces and assigns nonoverlapping horizontal bands to threads. Face ID -1 means background, depth inf means background; y=-1 maps to row 0. Pixel centers retain upstream mapping. Fully behind-camera triangles skipped; mixed-sign w triangles require caller clipping (explicit exception). NDC z range [-1,1]; normalized depth [0,1]. Degenerate triangles skipped. Pixel budget default 16M. Attribute projection is chunked and independent of native rasterization. No differentiability or GPU.
## Release restrictions
Hunyuan source and modifications retain the upstream LICENSE and NOTICE, and are research-only candidates in this draft. Its terms include territorial restrictions and a restriction on using the works or results to improve other AI models. Do not publish general-purpose wheels or use for other AI model improvement without resolving applicable license requirements; an independently licensed backend may be needed. PyMCubes is independent.
## Acceptance
Require correctness/reference comparisons, subprocess malformed-input cases, Clang ASan/UBSan, Windows/Linux wheel checks and measured wall time / peak memory. Benchmarks include 128^3 and 256^3 volumes, 100k/1M vertex propagation, 512/1024/2048 raster images, and single/multithread comparison. No speedup claims before measurements.
