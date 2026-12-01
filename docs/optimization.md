# Optimization / 优化算法

研究用途原生算法统一放在 optimization 下，各求解器保持独立构建和加载。

## 已实现

- GCO: 二值/多标签、成对能量、alpha-expansion 与 alpha-beta swap。
- TRW-S: 一般成对能量、非度量/非对称代价、原始浮点代价和能量下界。
- GraphCut: 成对离散优化公共入口，支持 gco、trws、qpbo 和 lsa_tr 后端。
- OptimizationResult: labels、原始目标能量、耗时；无法提供的指标返回 None。
- 原有 sindre_bind.gco 兼容路径指向同一个 Python 包及原生扩展。

## 候选（未接入，不作为已支持功能）

| 求解器 | 能力 | 上游 |
| --- | --- | --- |
| SRMP | 高阶因子能量优化 | https://pub.ista.ac.at/~vnk/software.html |
| TouchExpand | 特定问题的窄带图割 | https://vision.cs.uwaterloo.ca/code/ |

优先评估 SRMP；QPBO 先比较现有 thinqpbo。
成熟 Python 替代品已覆盖的算法不重复封装，除非能够证明独特功能或性能优势。
研究用途不等于无限制再分发；保留版权与许可并确认上游源码的分发条件。

## 接入门槛

1. 固定上游版本、记录源码出处与原始许可证。
2. 独立 CMake 选项及 NumPy 接口，避免强制依赖大型框架。
3. 明确能量定义、标签约束、部分解、下界等语义，不伪造结果。
4. 小图穷举对照、非法输入、极端容量、内存安全、真实数据与性能基准。
5. Windows 和 Linux wheel / sdist 构建安装测试，Ubuntu 22.04 等目标系统 ABI 验证。
6. 仅对数学问题兼容的后端共享接口；高阶因子等独立建模。

## 后续独立修复

现有 GCO 累积容量溢出、回调安全、MeshFix 解析及发布 ABI 问题仍需专项修复。
目录迁移不改变底层算法，也不宣称这些问题已经解决。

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
默认构建关闭，需 Boost thread/system；`pip install . -Ccmake.define.SINDRE_BUILD_REGION_PUSH_RELABEL=ON`。
目前单 worker，避免旧代码多线程异常跨线程传播；跨平台和多线程仍待验证。
独立 solve 接口返回 source=0、sink=1，并核对 cut/flow 一致性。
