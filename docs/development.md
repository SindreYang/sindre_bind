# 开发与发布

## 本地检查

Linux：`bash scripts/build.sh`；Windows：`scripts\build.bat`。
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

这两个选项默认开启。纯 Python 加密模块独立加载，可在原生模块被禁用时使用。

## 回归测试

测试覆盖畸形加密数据、密钥与完整性校验、同文件和硬链接保护、写入失败后的目标保留，
图割代价与穷举最优值对照、负索引、权重长度、空边、64 位数值和非连续数组，
以及小网格补洞、组件连接、面积过滤、非流形输入、数组隔离和独立对象生命周期。

原生内存检查：

```bash
pip install '.[test]' -Ccmake.define.SINDRE_SANITIZERS=ON -Ccmake.build-type=Debug
LD_PRELOAD="$(gcc -print-file-name=libasan.so):$(g++ -print-file-name=libstdc++.so)" \
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
python -m pytest tests/test_gco.py tests/test_meshfix.py -q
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


## Crypto 文件可靠性

- 密文 v1、AES-256-GCM 和 Scrypt 参数保持不变。
- 文件入口只接受普通文件；输入可通过符号链接读取，输出符号链接及输入/输出硬链接别名被拒绝。
- 自动识别和加解密使用同一个打开的文件；提交前检查源文件身份、大小、修改时间和状态变更时间。
  这是尽力检测并发修改，不是文件锁或文件系统事务；调用方仍应保证输入稳定。
- 单次 v1 文件明文大小上限为 64 GiB 减 32 字节；继续使用 1 MiB 分块。
- 正常异常时清理临时文件并保留已有目标文件。强制终止、系统崩溃仍可能留下
  .sbcr-*.tmp 文件，解密时可能含明文。使用受信任目录，禁止盲目清理其他活动进程的临时文件。
- 不协调多个进程或线程同时写同一个目标路径；成功提交的后写入者覆盖先写入者。
- 原子替换并不承诺断电后的目录元数据持久化，也不防御恶意进程修改目录。
