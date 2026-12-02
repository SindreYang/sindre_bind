# 经典算法接入专项（草稿）

目标：基于开源核心接入 DenseCRF、Instant Meshes、xatlas-python、LKH；保留原始算法与出处，不另写替代算法。C++20、Clang 优先、不引入 Boost。现有 main 为 C++17；本专项不擅自改变已发布模块的编译配置。

## 第一阶段：固定源码、修复明确缺陷、独立验收

`scripts/classic_backends.py` 固定四个上游提交，并在干净工作目录上执行可审查的源码补丁。保留上游 LICENSE；暂不将外部包加入默认依赖，不声称已完成正式集成。

| 算法 | 参考实现 | 首批补丁 | 待处理 |
|---|---|---|---|
| DenseCRF | lucasb-eyer/pydensecrf | 维度、非有限 unary/feature、迭代检查 | Eigen/Cython ABI、晶格索引溢出、所有权、重复调用；迁移 pybind11 |
| Instant Meshes | greenbrettmichael/pyinstantmeshes + 原核心 | 网格索引、重复索引、有限值、临时 OBJ 精度及写入错误 | 无文件内存入口、唯一私有临时目录、exit/assert、非流形/自交压力、旧 TBB |
| xatlas | mworchel/xatlas-python + jpcy/xatlas | 空数据、索引、有限值、空 atlas、图像下标 | forcecast 截断、RAII、重复 generate、并行及各属性边界 |
| LKH | fikisipi/elkai (LKH 3.0.8) | CPython 借用引用、错误清理、空 tour、分配失败 | setjmp 全局状态、原生分配清理、整数范围、异常退出、deprecated solver |

LKH/elkai 的上游许可限制非商业用途；不是 OSI 意义上的开源许可。仅用于研究，未经许可核对不得包含在公开或商业发行物中。其余库也须保留完整许可与第三方声明。

## 验证

使用独立虚拟环境，逐个构建而不是并行把四个库打包进主库：

```bash
python scripts/classic_backends.py xatlas --workspace /tmp/sindre-classics --wheel-dir /tmp/sindre-wheels
python -m pip install --no-index --find-links /tmp/sindre-wheels xatlas
python scripts/classic_backend_smoke.py xatlas
```

其它 backend 参数：densecrf、instant_meshes、lkh。每次重新准备源码必须使用空目录。Windows 采用对应的绝对路径。

## 合入正式模块的门槛

- Windows / manylinux CPython 3.12、3.13、3.14 实际构建和安装。
- ASan/UBSan、无崩溃输入、1,000 次重复调用、并发、超时、RSS 以及有效输出验证。
- 检查 64 位索引到 32 位的转换、非连续数组、NaN/Inf、空数组、极端规模、分配失败。
- 不隐式补洞、修复、自交处理或改标签。算法异常必须可见；隔离只能兜底，不代表原生缺陷已修复。
- 与原版相同输入比较精度、拓扑、耗时、内存。真实数据通过本地测试，病例不提交公共仓库。
- 正式版本使用自带固定源码的 wheel/sdist，核心 C/C++ 接入 CMake，避免运行时下载或依赖外部 Python 绑定。若旧 C/TBB 不能直接使用 C++20，独立目标处理并记录例外。

本草稿尚未完成原生构建、Sanitizer、稳定性验收或正式 API，不能视为生产版本。
 
## 主库集成进度

xatlas 核心及绑定已提交到 src/xatlas，默认参与主库构建。LKH 的 CMake 目标与 NumPy 接口已提交；完整源码尚未入 Git，采用固定版本的准备步骤验证同一 wheel，不依赖 elkai 外部安装：

```bash
python scripts/classic_backends.py lkh --workspace classic-lkh --stage-lkh
python -m pip install . -Ccmake.define.SINDRE_BUILD_LKH=ON
```

仅当准备好的源码存在时默认启用 LKH，当前普通 checkout 的默认 wheel 不包含 LKH。后续须将固定源码纳入版本管理并验证完整 sdist。LKH 保留原生 C 编译和 GIL，尚不支持并行线程求解。整数矩阵接口为初版，不提供任意 TSPLIB 字符串或隐式浮点缩放。所有新增代码以 CI 实际结果为准。

## DenseCRF / Instant Meshes 原生接入

```bash
python scripts/classic_backends.py densecrf --workspace native-sources --stage-native
python scripts/classic_backends.py instant_meshes --workspace native-sources --stage-native
python -m pip install . --config-settings "cmake.define.SINDRE_BUILD_DENSECRF=ON" --config-settings "cmake.define.SINDRE_BUILD_INSTANT_MESHES=ON"
```

DenseCRF 仅新增 pybind11 适配器，核心不重写。接口使用 N×C unary energy、N×D features（调用方预先缩放），首版支持 Potts compatibility。为保护原始 lattice 的 short key 和 int offset，暂有保守特征范围检查，后续需按实际坐标计算精确界限。保持 GIL。Instant Meshes 保留原始批处理入口，临时文件仍存在，但使用独立随机目录；不公开文件接口。暂以 C++17 编译旧 TBB 依赖，后续验证 C++20。三个尚未完整 vendoring 的库不宣称已可离线默认构建。本轮代码需 CI 验证。

## 原生内存入口与联合构建

Instant Meshes 的原始 batch_process 增加可选内存输入输出，保留原算法，不再经 OBJ 文件往返。默认 posy=4 使用纯四边形；显式 pure_quad=False 时保持原始四列编码（末索引重复代表不规则多边形的三角扇）。不自动修复零面积三角形，明确报错。旧 TBB 目标单独使用 C++11，主绑定使用 C++17；Windows 关闭 std::byte 冲突。DenseCRF 修复 Eigen Array 命名冲突。CI 同时构建四个算法，验证不依赖独立的上游 Python 包。完整源码尚未全部纳入 Git，下一步仍需验证完整离线 sdist。

## 统一 C++20（覆盖前述旧标准例外）

主库及所有纳入的 C++ 编译单元强制 C++20，C 语言核心继续按 C 编译。Instant Meshes 使用固定 oneTBB v2022.1.0（45587e94dfb6dfe00220c5f520020a5bc745e92f），以 parallel_invoke/global_control 替代废弃 task/scheduler API；BVH 几何逻辑保留。移除旧 TBB、旧编译标准、permissive 和静态 CRT 强制覆盖。旧的独立上游 wheel 仅为比较基线，并非发行组件。oneTBB 静态构建需实际验证；尚未完成源码全量入库、编译、压力和性能验收。

## 联合稳定性与官方支持的 TBB 运行库

oneTBB 上游不支持静态构建，改为动态运行库随 wheel 安装（Linux 同目录 SONAME + $ORIGIN，Windows 同目录 DLL），不增加用户安装步骤。Instant Meshes 优化线程增加异常转发、锁内状态更新和 RAII join，避免未捕获线程异常终止 Python。增加四库子进程重复/并发、异常网格、全量 Clang ASan/UBSan、包含全部第三方源码的 sdist 重建检查。sdist 测试预装构建依赖并禁用 pip 索引；不等价于断网沙箱，仍需核实 wheel 和运行库装载结果。源码准备步骤仍需要网络，完整 vendoring 尚未完成。泄漏检测暂关闭，独立 RSS/泄漏专项仍待补充。

## oneTBB 迁移的实际 CI 修复

旧 PSS 稳定排序依赖已移除的 tbb::task，替换为其原有回退路径 std::stable_sort，保留相等键顺序，非确定性路径继续使用 tbb::parallel_sort。不重写几何算法，不降低 C++ 标准。确定性排序可能比原并行 PSS 慢，必须进行同机基准评估。Windows 不再删除只读 Git pack，固定 oneTBB 在 scratch 工作目录 checkout 后仅复制源文件（不复制 .git）。独立上游基线与单独 LKH 矩阵改为手动触发，PR 自动验证仍包含六个四库联合构建、Clang、全量 sanitizer、源码归档重建。此修改尚待 CI 验证。

## C++20 回归修复（实际联合 CI）

修复 Optimizer lambda 中构造参数遮蔽成员的错误（this->mRes）；Instant Meshes 使用 Eigen 3.4.0 固定源码 3147391d946bb4b6c68edd901f2add6ac1f31f8c，替换旧 NanoGUI Eigen，不恢复被删除的 STL 接口。C++20 guard 不误判纯 C 翻译单元，MeshFix 显式要求 cxx_std_20。xatlas 异常输入测试不再导入未启用的 Instant Meshes。独立 xatlas 整数安全补丁同步纳入本 PR。源码归档要求新 Eigen 的头文件及许可。所有改动需重新经过实际 CI；DenseCRF Eigen 暂不更改，若实际构建发现兼容问题再按模块修复。

## Debug 崩溃诊断与 Windows 数学常量

Instant Meshes 核心使用 std::numbers::pi 替换非标准 M_PI，保持 double 常量语义。BVH 原先写入固定栈后才断言，现于每次写入前检查边界，超过容量抛出异常；并未禁用其他断言。批处理层级对象补 RAII 析构，复用原始 free() 清理邻接数组。上一轮 Debug sanitizer 构建成功，但 test_remesh 中 SIGABRT，具体断言未输出；本轮 CI 使用 pytest -s -vv 与失败后 GDB 原生线程回溯，不宣称已定位或修复该 SIGABRT。Linux Release 上一轮 30 功能 + 4 压力通过，完整 sdist 34 通过；Windows 与全库 sanitizer 仍需重验。BVH 超深时返回明确错误而非隐式修改网格。

## oneTBB ASan 上游修复

上一轮 17a2fa24 的专项 CI 46707608313：六组 Linux/Windows Python 3.12–3.14 联合构建、Clang 18 C++20、完整源码归档全部通过（8/9），唯一失败为 Debug ASan/UBSan。GDB 证实 SIGABRT 位于 oneTBB 2022.1.0 的 governor.cpp get_stack_attributes，断言 &stack_limit > stack_limit；ASan fake stack 地址不能与 pthread 实际栈地址这样比较。升级至上游正式 v2023.2.0（41158a44ab3fb7ac5df7f99ef82626c87607447f），其 governor.cpp 已包含 GCC/Clang ASan 检测并为 ASan 使用上游栈地址回退逻辑。保持所有 sanitizer 和断言开启。关闭不需要的 TCM、示例、malloc proxy，仍随 wheel 打包动态 oneTBB。新版依赖的全平台兼容性、sanitizer 和性能需要重新验证，不能沿用旧版本的通过结论。源码归档重建已经通过但仓库 vendoring 仍未完成。

## 正式分发完整性

常规 CI wheel 与 Release wheel/sdist 构建之前执行相同固定源码准备；cibuildwheel 显式开启四个模块并将 SINDRE_REQUIRE_CLASSICS/LKH 设为 1，禁止缺失模块时跳过验收。归档检查确认四个原生扩展和 oneTBB 动态库、许可文件存在；Ubuntu 22.04 从实际 manylinux wheel 安装再执行测试。构建仍需联网准备固定源码，完成后的 sdist 可用已安装的构建依赖重建。源码未全部提交入 Git，不能将此方式称为完整 vendoring。此变更尚待打包 CI 验证，未创建标签或发布。

## LKH 有符号溢出与 main 同步

5e6bba40 专项 8/9，oneTBB ASan 原崩溃消失，LKH GenerateCandidates.c:100 报 0 - INT_MIN。候选 Alpha 中间值改用上游 GainType（long long），在减法前提升操作数，固定边保留 INT_MIN，非固定边低端限制至 INT_MIN+1，超过 MaxAlpha 的候选仍排除；避免构造数组首元素之前的指针。新增零代价、非对称、较大权重的 3 节点精确解对照。同步 main 15715838，保留 MMGS、MeshFix 和 SRMP 的修复。发布和完整 sdist 阶段同时准备固定 MMG 源码；普通源码 checkout 可沿用 MMGS 原 FetchContent 路径。新提交仍需 CI 验证，不宣称已通过或完成全源码 vendoring。

## Windows wheel 动态库修复

5ec89390 的 Windows 三组源码安装验证均通过，但正式 cibuildwheel 在 delvewheel 阶段失败。cp314 日志已证明 CMake 安装 sindre_bind/tbb12.dll，并成功生成原始 wheel；delvewheel 默认从外部搜索导致找不到已存在的 DLL。使用官方 --ignore-existing 与 --analyze-existing，保留内置 DLL 并检查其传递依赖，不跳过 repair。将 Windows oneTBB 目标 OUTPUT_NAME 改为 sindre_tbb_2023_2_0，避免与其他包的 tbb12.dll 混用；由 CMake 链接目标和安装目标同步处理名称。归档检查要求包内私有 DLL 并拒绝通用 tbb12.dll。实际 wheel 安装及全库测试仍为强制门槛。该补丁独立分支暂存，避免取消尚在执行的 ASan 专项。

## ASan Debug 压力时限复核

5ec89390 的专项 37 passed / 1 failed，DenseCRF、LKH、xatlas 的隔离压力均通过；Instant Meshes 基础测试通过，压力子进程到 600 秒总时限时仍在重复执行。最后一次完整调用在 18:23:29.009 完成，下一次调用在 18:23:29.010 开始，18:23:32.602 被总时限终止。因此不能将该日志断言为死锁。保留 100 顺序 + 40 线程池调用和异常网格用例，增加每次操作/线程池进展的 faulthandler watchdog（Release 60 秒，ASan Debug 120 秒）、每十次进展时间；ASan Debug 总时限 1800 秒，Release 600 秒保持不变。若独立操作阻塞，子进程打印栈并以非零状态退出，禁止仅延长时限掩盖卡死。Linux 正式 wheel 及 Ubuntu 22.04 实际安装已通过；Windows DLL 修复一并纳入此次 PR 更新。尚需最新构建、完整压力、性能和泄漏专项验收。

## 独立性能与泄漏验收

固定种子 DenseCRF（2k/20k/100k 点，8 类，5 次迭代），闭合细分球 Instant Meshes/xatlas（128/2048/8192 面），LKH（32/128/512 节点圆周整数距离）。每个规模独立进程，预热 3 次，计时 5 次并验证结果；小规模重复 30 次记录当前 RSS。RSS 仅反映驻留内存趋势，不直接证明泄漏。独立 Debug LeakSanitizer 子进程每个后端执行 20 次生命周期调用，启用 detect_leaks=1、无预设抑制规则、保留原始日志及 JSON；有报告时必须区分 Python/NumPy 运行时与原生模块。暂不设未经测量的性能阈值或声称与上游等速。新工作流先在独立分支运行，不打断 PR 主验收。

## xatlas OpenNL 与泄漏复验

245f4aa9 Release 12 组全部通过，LSan 发现 xatlas 球面参数化在 OpenNL 的不匹配函数指针调用触发 UBSan（nlSparseMatrixDestroy，4047 行）。将 CRS、Sparse、Jacobi 的六个回调统一为 NLMatrix 签名，在回调内恢复实际类型，移除不兼容函数指针转换；修正稀疏矩阵 row 初始化使用 m 行，以及 qsort 比较器三态返回值。算法主体不重写。其它三个模块退出时的 LSan 报告主要来自 CPython 分配路径，不能据此判定无泄漏或确认原生泄漏。独立同环境预热基线与 20 次调用子进程，在解释器存活时执行真实 __lsan_do_recoverable_leak_check，保留未抑制日志，任一失败仍使验收失败；不把解释器退出时的内存报告混入作用域验收。Windows Python 3.14 正式私有 DLL wheel 已通过，3.12/3.13 待完成。此次测试分支暂不覆盖正在执行的 PR CI。main 已推进至 07dd367b，需后续三方合并并补齐中文注释规范。

## 集成最新 main 与 Windows 已验收修复

独立 Windows 私有 DLL 分支 fd16ff9 的正式 wheel 3/3 成功。将关闭 MSVC 隐式链接的补丁与 xatlas OpenNL 修复、性能和作用域泄漏检查整合。同步 main 07dd367b 的中文注释、运行时文档及 CI 审查要求，保留原有所有维护文件变化。此集成分支还需补齐新增经典算法文件的中文注释及原生运行时文档，不宣称已经满足规范。

## Instant Meshes 线程池与 GIL

7d5ba44 的 ASan Debug 完成 100 次顺序调用（460.21 秒），线程池阶段 watchdog 120 秒超时；日志表明超时前仍有原生计算进展，所有 Python 工作线程停留在 remesh，不能仅据此确认原生死锁。纯 C++ batch_process 使用本地矩阵，因此在该作用域释放 GIL，同时使用独立原生 mutex 串行保护上游进程级状态；先释放 GIL 后锁定，先解锁后恢复 GIL。输入验证、数组创建和输出验证仍持 GIL。不缩减压力调用数或关闭检测。同步补充四模块 Python 入口及 DenseCRF 原生接口中文文档；其余维护脚本、xatlas 原生导出及文件头仍需审查。

## 最终文档审查

fe6dd1b 的独立 CI 46782570065：57 个 Python 文件、416 个节点、55 个其他文件头，错误 0；10 个文档修改文件 AST 完全一致。b54ff3a 全库 CI 除旧版文档审查外 15 项全部通过。补齐 Instant Meshes 与 LKH 的原生导出文档，并扩展安装包运行时文档测试；未改变求解器行为。新版本须再次验收。

## 预热基线与文档生成器复验

21b90f8 的源码检查仍为 errors=0，失败仅来自将后续新增的 C/C++ 运行时文档字符串误判为纯 Python AST 修改。纯注释比较保留 fe6dd1b 对 b54ff3a 的 10 文件基线；当前生成器继续检查 Python 语法及中文文档，原生编译和运行时接口测试另行验证。DenseCRF 的预热基线两次报告相同 184 字节 CPython 类型/字典分配残留，而 20 次调用组均为 0；将两组预热统一为 3 次，保留未抑制 LSan、失败条件及完整调用次数。尚未证实残留来源，不将其直接豁免。
