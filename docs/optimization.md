# Optimization / 优化算法

研究用途原生算法统一放在 optimization 下，各求解器保持独立构建和加载。所有后端均遵循 [项目开发原则](design-principles.md)，以算法正确性、稳定性和原生进程安全为接入门槛。

## 已实现

- GCO: 二值/多标签、成对能量、alpha-expansion 与 alpha-beta swap。
- TRW-S: 一般成对能量、非度量/非对称代价、原始浮点代价和能量下界。
- GraphCut: 成对离散优化公共入口，支持 gco、trws、qpbo、lsa_tr 和 srmp 后端。
- OptimizationResult: labels、原始目标能量、耗时；无法提供的指标返回 None。
- 原有 sindre_bind.gco 兼容路径指向同一个 Python 包及原生扩展。

## 上游来源与使用范围

所有七个研究后端已提交源码及独立封装；以 CI 和真实数据验证为准。研究用途不等于无限制再分发，保留原版权和许可。

## 接入门槛

1. 固定上游版本、记录源码出处与原始许可证。
2. 独立 CMake 选项及 NumPy 接口，避免强制依赖大型框架。
3. 明确能量定义、标签约束、部分解、下界等语义，不伪造结果。
4. 小图穷举对照、非法输入、极端容量、内存安全、真实数据与性能基准。
5. Windows 和 Linux wheel / sdist 构建安装测试，Ubuntu 22.04 等目标系统 ABI 验证。
6. 仅对数学问题兼容的后端共享接口；高阶因子等独立建模。

## 后续独立修复

GCO 内部残量容量已加宽，仍需验证极端数值、回调安全及发布 ABI。MeshFix 以 main 已合并的独立专项为准，不在本 PR 修改。

## TRW-S

```python
from sindre_bind.optimization import GraphCut, trws
result = GraphCut(unary, edges, weights, smooth).solve(method='trws', n_iter=100)
result = trws.solve(unary, edges, weights, smooth, max_iterations=100, tolerance=1e-8)
print(result.labels, result.energy, result.lower_bound)
```

边要求有序，支持负边权和非对称矩阵；正 Potts 边使用紧凑快速表示，其他采用完整矩阵。
默认 100 轮，停止阈值 1e-8；收敛状态未知时返回 None。当前固定标签数量，最多 4096 标签。
一般成对矩阵每条边需 O(K²) 内存；不适合无条件用于超大多标签图。
构建选项 SINDRE_BUILD_TRWS 默认开启。原始许可及源码来源见 src/optimization/trws/vendor。

## QPBO
原生 roof-duality 二值优化，支持每条边的 2x2 矩阵，保留 -1 未确定标签。
qpbo.solve(unary, edges, weights, pairwise, weak=True) 返回 QPBOResult，部分解的 energy 为 None。
GraphCut 支持 method='qpbo'，仅限二值问题。构建选项 SINDRE_BUILD_QPBO。

## LSA-TR
独立按论文第 2.1 节实现 Hamming 信赖域变体（非 MATLAB 源码直接绑定）。
保留子模项，对超模项局部线性化，使用 QPBO 求解子问题，只接受原始能量下降的候选。
支持完整二值解和初始标签，不保证非子模问题的全局最优。构建选项 SINDRE_BUILD_LSA_TR。

## RegionPushRelabel（实验性独立构建）
上游 v1.08 原生规则网格最大流；二维四邻域、三维六邻域、非负整数容量。
默认构建暂时关闭（等待跨平台及安全验证），无 Boost 依赖，随项目统一使用 C++20 标准库；`pip install . -Ccmake.define.SINDRE_BUILD_REGION_PUSH_RELABEL=ON`。
目前单 worker，避免旧代码多线程异常跨线程传播；跨平台和多线程仍待验证。
独立 solve 接口返回 source=0、sink=1，并核对 cut/flow 一致性。

## SRMP
官方 v1.02 高阶离散能量求解器。使用 `srmp.solve(unary, [(indices, table), ...])`；
各节点目前共享 K 个标签，表轴顺序与 indices 一致。返回原能量和下界。
GraphCut 也支持 method='srmp' 的成对问题。密集高阶表有内存限制。

## TouchExpand
官方 3D 窄带图割源码及其配套 maxflow。研究用途。
`touch_expand.solve(tlinks, smoothness=1, initial=None, neighborhood=6, full=False)`。
(z,y,x) 整数体素，正 terminal cost 偏向 source=1，负值偏向 sink=0。
可提供粗分割；默认 unary 符号初始化。full=True 为全图对照。
返回原始非负 cut 能量及活跃节点数，不把窄带内部 flow 当成完整能量下界。

### 原生安全回归
GCO 的 Block/DBlock 分配释放不匹配已定位（CI #46691947953，ASan）。修复池释放方式、分配失败路径及回调重入；新增独立进程回调和重复生命周期回归测试。修复是否有效以新提交的 sanitizer 日志为准。Windows 全库构建仍依赖已合并 MeshFix 的 C++20/MSVC 兼容性修复，不在本专项修改 MeshFix。

SRMP 安全复核（CI #46696725606）：UBSan 发现 InitSRMP 将排序编号存入空指针并进行指针加法。改用独立整数顺序字段，避免未定义行为；新增随机高阶因子、孤立节点和不连通图的穷举回归。未关闭 sanitizer。Linux 运行时检查即使 Windows 矩阵失败也会独立执行，完整 Windows 构建依然为正式验收要求。

RegionPushRelabel 安全复核（CI #46697244718）：三维网格的预计算邻接位掩码被误当作位索引，导致移位 32 位的未定义行为。修复为直接合并掩码，增加三维跨块、非等边网格回归。SRMP 与 TouchExpand 已通过该轮 sanitizer 对应测试；全套仍需复验。

CI #46699813295 的 GCO、TRW-S、QPBO、LSA-TR、SRMP、TouchExpand、RegionPushRelabel 全部现有测试已通过 Clang ASan/UBSan（未启用 leak 检测）。新增独立 MSVC/GCC 优化模块测试和跨分页随机有向网格与 QPBO 精确下界对照；完整 Windows wheel 验收仍保留，MeshFix 不在此 PR 改动范围内。新增 100000 请求规模的性能基准，结果须以新一轮 CI 为准。

### SRMP 批量成对图接口
成对图使用连续 NumPy 数组一次性传入原生模块，不再为每条边构造 Python scope/table 对象。原生端保留独立可写代价缓冲，使用原版 Energy::AddFactor 与 Solve；高阶因子接口保持不变。新增与原通用因子入口的随机有向、非对称及有符号代价对照。十万节点链式图上一版 Clang 18 中位数 1024.40 ms（CI #46700323609），新版本性能提升须经基准复测，同一机器对比为准。
