# 开发与发布

本文件说明具体构建与发布流程。所有原生模块和 PR 均须遵循 [项目开发原则](design-principles.md)：C++20、Clang 优先、稳定与进程安全优先。

## 注释与接口文档检查

所有新增或修改代码必须遵循 [中文注释与接口文档规范](comment-style.md)。每个自行维护且支持注释的文件必须有中文文件头；所有具名函数和类（包括私有及内部实现）必须有 Google 风格中文文档。公开 Python API 和 pybind11 导出接口须在实际安装的 wheel 或源码安装版本中检查中文 docstring；不能仅检查源文件里的注释。新增公开接口应补充相应运行时文档测试。纯注释变更不应修改算法、接口签名、默认参数或返回行为。

## 本地检查

所有原生模块统一要求 C++20，CMake 不允许降级为旧标准。推荐 GCC 11+、Clang 14+、MSVC 2022；仅使用实际受支持的 C++20 特性，不额外引入 Boost。Linux wheel 固定 manylinux_2_28 构建基线，保持 Ubuntu 22.04 等系统的兼容目标。

工具链固定策略（本地 CMake 仍允许选择编译器）：

| 用途 | 工具链 |
| --- | --- |
| Linux 本地开发 / CI | Clang 18 + libstdc++ |
| Linux wheel 发布 | GCC + libstdc++，manylinux_2_28 |
| Windows wheel 发布 | MSVC，Visual Studio 2022 |
| Windows 补充编译 | clang-cl，Visual Studio ClangCL |
| 原生安全检查 | Clang 18 ASan / UBSan |
| 静态分析 | clang-tidy 18，维护的 wrapper.cpp |
| Linux 运行兼容性 | Ubuntu 22.04 实际安装 wheel 并运行测试 |

Linux：`bash scripts/build.sh` 默认选择 clang-18/clang++-18（允许通过 CC/CXX 覆盖）；Windows：`scripts\build.bat`。
CI 和 wheel 发布通过 SINDRE_EXPECT_COMPILER 校验 C/C++ 编译器类型，正式发布禁止自动换用其他编译器。
Windows 3.12–3.14 wheel 按 ABI 拆分任务，避免单任务编译时间过长。Ubuntu 22.04 wheel 安装测试是发布门槛。
也可以使用当前虚拟环境运行 `python -m pip install '.[test]'` 和 `python -m pytest tests -q`。

构建 wheel / sdist：

```bash
python -m pip install build
python -m build
```

不要将 `dist/`、`.pyd`、`.so` 或 wheel 提交到仓库。
修改 C++ 后必须重新构建安装；测试始终针对实际安装的原生模块运行。

按需禁用原生模块（禁用模块不会携带其原生扩展，调用时会明确导入失败）：

```bash
pip install . -Ccmake.define.SINDRE_BUILD_GCO=OFF
pip install . -Ccmake.define.SINDRE_BUILD_MESHFIX=OFF
```

以上选项默认开启。TRW-S 可使用 `-Ccmake.define.SINDRE_BUILD_TRWS=OFF` 禁用。纯 Python 加密模块独立加载，可在原生模块被禁用时使用。

## 回归测试

测试覆盖畸形加密数据、密钥与完整性校验、同文件和硬链接保护、写入失败后的目标保留，
图割代价与穷举最优值对照、负索引、权重长度、空边、64 位数值和非连续数组，
以及小网格补洞、组件连接、面积过滤、非流形输入、数组隔离和独立对象生命周期。

原生内存检查：

```bash
CC=clang-18 CXX=clang++-18 pip install '.[test]' -Ccmake.define.SINDRE_EXPECT_COMPILER=Clang -Ccmake.define.SINDRE_SANITIZERS=ON -Ccmake.define.SINDRE_BUILD_REGION_PUSH_RELABEL=ON -Ccmake.build-type=Debug
LD_PRELOAD="$(clang++-18 -print-file-name=libclang_rt.asan-x86_64.so):$(g++ -print-file-name=libstdc++.so)" \
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
python -m pytest tests -vv -s
```

泄漏检测关闭是为了避免 Python/第三方解释器的进程退出缓存干扰；越界、释放后访问和未定义行为仍导致失败。

## 发布

1. 同时更新 `pyproject.toml`、`CMakeLists.txt`、`python/sindre_bind/__init__.py` 中的版本。
2. 确认 main 的 CI 通过。
3. 推送版本标签，例如 `git tag v1.1.0`、`git push origin v1.1.0`。
4. Release 工作流重新构建并测试，只在全部通过后发布 GitHub Release。

PyPI 可选配置：在 PyPI 项目中新建 GitHub Trusted Publisher，仓库设为 `SindreYang/sindre_bind`、
workflow 为 `release.yml`、environment 为 `pypi`；在 GitHub 新建 `pypi` 环境，按需设置审核人；
添加仓库变量 `PYPI_PUBLISH_ENABLED=true`。无需在仓库储存 PyPI token。
关闭该变量不会影响 GitHub Release。默认不自动创建版本标签，不会因 main 提交而上传 PyPI。

## 优化算法

所有原生优化后端放在 `src/optimization/<solver>/`，对应 Python 包为
`sindre_bind.optimization.<solver>`。各自提供 CMake 构建选项、输入检查和回归测试。
详见 [优化算法架构与候选](optimization.md)。

## 性能基准

使用 `python benchmarks/native_benchmark.py --sizes 1000 10000 --repeats 3 --output benchmark.json`（Linux，须安装启用全部后端的版本）。每种算法/规模在独立子进程执行，记录预热后的中位耗时、最小/最大耗时、峰值进程 RSS 和正确性结果。CI 分别用 GCC/Clang 生成报告。不同 runner 的结果存在机器差异，不直接作为严格编译器速度比；需在同一机器同配置复测。当前是合成基线，不代表真实病例、最困难图或百万级压力验证。旧版本可使用 `--methods gco` 对照。不得以测试失败或不同目标函数的结果作为加速证据。

## MeshFix 稳定性专项

常规测试自动在独立子进程中执行 1,000 次连续修复、4 线程/200 次调用、
24 个固定随机种子（96 次异常网格操作）以及约 10 万面的补洞测试。
段错误、超时、断言和非法输出均视为测试失败；原生算法通过正常 Python 异常报告
不可修复网格是允许的。Linux 非 ASan 环境同时记录预热后的 RSS（仅粗略泄漏检测）。
ASan/UBSan 使用同一批测试，但不根据 ASan 的分配器缓存判断 RSS。

百万面专项在 Linux CPython 3.12 非 ASan CI 中执行，也可本地设置 MESHFIX_STRESS_MILLION=1 或直接运行下方命令。约 100 万面，只验证局部补洞及组件相关操作，不是百万面全量自交修复：

```bash
python -X faulthandler tests/meshfix_stress.py million
```

真实病例不提交到公共仓库。由调用方的 SindrePy 或其他读写工具将本地模型转换为
包含 `vertices`、`faces` 的 NPZ，再分别以独立进程执行：

```bash
python -X faulthandler tests/meshfix_stress.py real --input case.npz --operation fill
python -X faulthandler tests/meshfix_stress.py real --input case.npz --operation clean
python -X faulthandler tests/meshfix_stress.py real --input case.npz --operation join
python -X faulthandler tests/meshfix_stress.py real --input case.npz --operation repair
```

每次输出 `STRESS_RESULT` JSON，包含操作结果、耗时、面数及可用的 RSS。
建议上层进程设置超时并保留原始网格；若子进程崩溃，不使用未完成的输出。

优化模块跨平台专项：CI 独立构建 `SINDRE_BUILD_MESHFIX=OFF` 和 `SINDRE_BUILD_REGION_PUSH_RELABEL=ON`，分别验证 GCC/MSVC，完整发行 wheel 的全库构建和回归仍为独立门槛。性能基准 CI 增加 100000 请求规模；网格规模按立方体实际体素数记录，不将独立机器耗时直接视为加速比。

### MSVC C++20 兼容及 SRMP 复验
MeshFix 的内部文件扩展名比较函数仅改为接收 const char*，并以 unsigned char 调用 tolower；不修改网格算法、公开 Python API 或全库 C++20/MSVC 发布策略。完整 Windows CPython 3.12–3.14 wheel 仍需全部通过。

SRMP 同机 A/B 基准：`python benchmarks/native_benchmark.py --methods srmp srmp_general --sizes 1000 10000 100000 --repeats 3 --output benchmark.json`。两条路径使用相同输入、原生求解器、编译器与机器；分别测量批量成对入口与旧逐因子入口，报告 SRMP_COMPARISON（能量一致、速度比和峰值进程 RSS）。默认 CI 性能矩阵自动包含两条路径。结果以实际日志为准，不以跨 runner 的时间直接宣称加速。

## Crypto 文件可靠性

- 密文 v1、AES-256-GCM 和 Scrypt 参数保持不变。
- 文件入口只接受普通文件；输入可通过符号链接读取，输出符号链接及输入/输出硬链接别名被拒绝。
- 自动识别和加解密使用同一个打开的文件；通过句柄元数据检查大小、修改时间和状态变更时间，通过路径设备号与文件索引检查源身份。
  路径时间戳不参与身份比较，避免 Windows `stat()` 与 `fstat()` 精度差异造成误报。这是尽力检测并发修改，不是文件锁或文件系统事务；调用方仍应保证输入稳定。
- 单次 v1 文件明文大小上限为 64 GiB 减 32 字节；继续使用 1 MiB 分块。
- 正常异常时清理临时文件并保留已有目标文件。强制终止、系统崩溃仍可能留下
  .sbcr-*.tmp 文件，解密时可能含明文。使用受信任目录，禁止盲目清理其他活动进程的临时文件。
- 不协调多个进程或线程同时写同一个目标路径；成功提交的后写入者覆盖先写入者。
- 原子替换并不承诺断电后的目录元数据持久化，也不防御恶意进程修改目录。

