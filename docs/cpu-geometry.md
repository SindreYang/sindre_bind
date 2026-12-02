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
The port retains signed-area barycentric coverage and perspective correction. Replaces integer depth packing with floating-point depth, clips pixel bounds before integer conversion, precomputes projected faces and assigns nonoverlapping horizontal bands to threads. Face ID -1 means background, depth inf means background; y=-1 maps to row 0. Pixel centers retain upstream mapping. Fully behind-camera triangles skipped; mixed-sign w triangles are clipped against the homogeneous frustum and a relative positive-w numerical guard (1e-12), with barycentrics remapped to original vertices. Positive-w triangles retain the fast path. Cross-camera clipping regression is pending CI. NDC z range [-1,1]; normalized depth [0,1]. Degenerate triangles skipped. Pixel budget default 16M. Attribute projection is chunked and independent of native rasterization. No differentiability or GPU.
## Release restrictions
Hunyuan source and modifications retain the upstream LICENSE and NOTICE, and are research-only candidates in this draft. Its terms include territorial restrictions and a restriction on using the works or results to improve other AI models. Do not publish general-purpose wheels or use for other AI model improvement without resolving applicable license requirements; an independently licensed backend may be needed. PyMCubes is independent.
## Acceptance
Require correctness/reference comparisons, subprocess malformed-input cases, Clang ASan/UBSan, Windows/Linux wheel checks and measured wall time / peak memory. Benchmarks include 128^3 and 256^3 volumes, 100k/1M vertex propagation, 512/1024/2048 raster images, and single/multithread comparison. No speedup claims before measurements.

## First measured baseline (PR #8, f3e56a29770fe0bc95a84a7835fda5631401e62f)
Source: https://github.com/SindreYang/sindre_bind/actions/runs/46708839515
Linux Clang Release 34/34 tests, ASan/UBSan 34/34. Synthetic inputs, median of three runs, process peak RSS includes Python and input allocation.
| Case | Median ms | Peak RSS MiB |
| --- | ---: | ---: |
| MC 128³ | 30.32 | 65.38 |
| MC 256³ | 267.82 | 289.37 |
| Inpaint ~100k vertices, 16 channels | 100.36 | 65.47 |
| Inpaint 1M vertices, 16 channels | 1264.51 | 364.44 |
| Raster 512², 1/4 threads | 18.71 / 16.75 | 60.77 / 61.22 |
| Raster 1024², 1/4 threads | 30.86 / 22.39 | 79.90 / 80.23 |
| Raster 2048², 1/4 threads | 80.60 / 49.41 | 151.94 / 152.08 |

Windows first attempt failed before compilation due to unquoted pip config settings in PowerShell; fixed in a7ca280aa7d08904462f9302dc86a9bc54ab305b, rerun required. These numbers are baseline measurements, not proof of superiority. Merge gate: no known correctness/memory-safety failures; all selected native and wheel jobs green on final head; repeat representative large-scale tests and compare with original upstream on comparable inputs and environment. Document regressions, resource limits, remaining functional constraints and licensing before release. Do not bypass failing tests.

## Second-stage changes
Previous fixed-head specialized Linux Release, ASan/UBSan and Windows MSVC all passed: https://github.com/SindreYang/sindre_bind/actions/runs/46709519610 (175127c). Current head adds camera-plane clipping and original barycentric regression, and a same-run PyMCubes 0.1.6 reference comparison (float32/float64, 128³/256³ and strided randomized fields). PyMCubes/SciPy is installed only in reference CI, not as a runtime dependency. Latest results pending. Upstream smoothing depends on SciPy; not part of the C++ extraction kernel. The Hunyuan ports still need comparable reference benchmarks and release/license review.

## 第三阶段：主分支同步及精度回归
- 已同步 MMGS 主分支，合并提交 77a968b。专项任务 https://github.com/SindreYang/sindre_bind/actions/runs/46711654754 ：Linux Release 37/37，ASan/UBSan 37/37，Windows MSVC 通过；相机裁剪与原始顶点映射回归通过。
- 官方 PyMCubes 0.1.6 对照首轮失败：面索引相同，顶点最大绝对误差 1.20730512e-08。检查上游 Cython 签名确认阈值参数为 float，原生封装为 double。对照脚本现对双方传入完全相同的 float32 可表示阈值（6d50755），保持 1e-12 容差和完全相同面索引的验收要求；新增解析平面测试保护原生 double 精度（081c9e7）。复验尚待 CI。
- 本轮 Linux Release 合成数据中位耗时：128³ 23.98ms、256³ 230.39ms；约 10 万顶点 85.57ms、100 万顶点 1099.69ms；2048² 光栅化 1/4 线程 71.12/47.82ms。不同运行器之间的绝对耗时不可作为严格提速证明。

## 第四阶段：二维特征反投影与多视图融合
- `rasterizer.project_to_mesh`：原生 C++ 连续像素属性按重心坐标、可选非负置信度累积至原始顶点；float32 输入，float64 累积/输出，输出含顶点观测权重。背景像素不参与运算，未观测顶点为零；不用于离散标签。
- `fuse_multiview`：逐视图累计未归一化值和权重后统一归一化，避免逐视图平均导致权重失真。每个视图的累积数组受默认 1 GiB 预算约束，融合最多同时持有两组数组。
- `render_multiview`：生成器，按列向量约定的 (4,4) MVP 矩阵依次光栅化，不缓存所有视图。
- 反投影原生实现直接遍历像素与三角面三个顶点，不生成 (H*W,3,C) 临时数组。暂为单线程，后续根据实际性能决定是否并行；禁止在调用期间修改输入缓冲区。
- 新增解析参考、置信度加权、不可见顶点、无效输入及多视图测试。基准覆盖 512²/1024²/2048² 的 16 通道以及 256² 的 256 通道特征。最新实现尚待 CI 验收。

## 第五阶段：高级接口与可选体素平滑
- e24cc71 专项验收 3/3 通过：https://github.com/SindreYang/sindre_bind/actions/runs/46713284611 。Linux Release/ASan/UBSan 43/43。官方 PyMCubes 0.1.6 对照的面索引一致、坐标误差容限 1e-12 通过；128³ float32/float64 耗时上游 47.12/46.53ms、本库 20.32/19.52ms，256³ 上游 397.48/391.02ms、本库 196.02/208.92ms，同环境加速比 1.87–2.38。
- ec05f24 新增面属性补全（共享边；非流形边星形邻接）、int64 标签投票、概率归一化、UV 属性烘焙及批量光栅化。Linux Release 测试 51/51，ASan/UBSan 51/51；新提交使旧任务其余步骤取消：https://github.com/SindreYang/sindre_bind/actions/runs/46714344110 。
- PyMCubes 平滑保留上游二阶差分能量及投影 Jacobi 方法，稀疏矩阵构造向量化，增加常量场、零对角、窄带大小限制。使用可选 SciPy（`pip install sindre_bind[smoothing]`），基础提取无需 SciPy。默认 auto 在不超过 64³ 个体素时选择约束平滑，否则选择高斯平滑；这是本库保守的资源策略，与上游 auto 阈值不同。显式 constrained 不自动回退，默认窄带上限 50 万。新增参考对照和边界测试待 CI。
- 本项目定位为学习与研究。保留各上游来源、许可与使用限制，不将商业发布作为当前开发目标。

## 第六阶段：高维反投影并行实验
- 低维继续使用原生串行单遍计算；高维按通道独占区间分片，先完整校验输入和累计权重，再由工作线程处理连续属性。每个通道的像素累积顺序不变，不使用原子操作，不复制整组顶点属性数组。
- `project_to_mesh` 与 `fuse_multiview` 增加 `threads=0`，自动模式仅在通道数 >=128 且像素数 >=65536 时尝试最多 4 线程；显式线程数 0–32，受每分片至少 32 通道限制。
- 增加 64/129/256 通道单线程与多线程精度回归；同环境基准对比 256²/512² 的 256 通道耗时与峰值 RSS。基准断言改为分块，以避免高维临时复制污染内存结果。性能收益尚待验证。
- 010633b 全库 CI 15/15、专项 CI 3/3 通过。0b75c52 已同步全库中文注释规范，文档审查和 sdist 初步通过；新的并行实验需重新验收。

## 最终性能验收与默认策略
- 455d943 专项 CI 3/3、全库 CI 16/16 通过；Linux Release 60/60。官方 PyMCubes 0.1.6 精度对照通过，同环境 1.92–2.39 倍加速。源码：https://github.com/SindreYang/sindre_bind/actions/runs/46717985682 。
- 256 通道反投影，256² 单/四线程 56.49/64.96ms、峰值 RSS 231.32/231.41MiB；512² 单/四线程 155.97/167.43ms、峰值 RSS 427.48/427.66MiB。此 CI 环境未观察到并行收益，因此默认 threads=0 恢复串行；显式线程数用于研究，并保留精度回归。相较之前自动并行策略，此处为有实测依据的默认行为调整。
- 光栅化 2048² 单/四线程 61.35/37.31ms；该独立模块的线程策略保持不变。最终调整后仍须通过 CI，不跳过回归。混元后端仅用于研究，保留上游许可限制；不据此宣称可自由发布或用于训练其他模型。
