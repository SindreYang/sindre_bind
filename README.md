# sindre_bind

Python 与 C++ 混合工具库，提供网格修复、图割优化和经过认证的加密。

支持 Windows / Linux 64 位；CI 构建和测试 CPython 3.12、3.13、3.14 的 x64 安装包。
不提供自由线程 Python、32 位或 macOS 安装包。

## 安装

```bash
pip install sindre_bind
```

从源码安装需要 C++17 编译器（Windows 使用 Visual Studio C++ Build Tools，Linux 使用 GCC/Clang）。
CMake、pybind11 和构建工具通过 PEP 517 自动安装：

```bash
pip install .
pip install '.[test]'
python -m pytest tests -q
```

安装包从源码构建，只携带当前 Python ABI 和平台的原生模块；不再携带预编译的跨平台二进制文件。
三个模块独立按需导入：

```python
from sindre_bind import crypto, gco, meshfix
```

## 快速示例

完整的可运行示例位于 [`examples/`](examples/)，覆盖加密、图割和网格修复。
安装库后从仓库根目录运行：

```bash
python examples/quickstart.py
```

示例默认把生成的文件写入 `example_output/`，也可以用 `--output` 指定输出目录。

## 网格修复

```python
import numpy as np
from sindre_bind.meshfix import MeshFix

vertices = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=float)
faces = np.array([[0,2,1], [0,1,3], [1,2,3]], dtype=np.int64)

mesh = MeshFix(vertices, faces)
mesh.fill_holes()                        # 仅补洞
v, f = mesh.to_numpy()
```

- `fill_holes(max_edges=0)`：填补边界孔洞；0 表示不限制边界边数。返回是否新增了面，不保证全部孔洞均已填好。
- `remove_small_components(min_area=None)`：按面积阈值删除组件；默认只保留面数最大的组件。
- `join_components(max_distance=0.5)`：仅连接不同组件的边界；采用精确的组件感知 KD-tree 搜索。
- `clean()`：运行原生退化面和自相交清理，返回是否达到原生清理目标。
- `repair()`：按显式参数组合操作；默认删除其他组件、补洞、清理。可通过关键字关闭任一步；清理失败抛异常。
- `mesh_fix(vertices, faces, ...)`：保留原一键修复入口，内部委托给同一个类。
- 构造与未执行操作的 `to_numpy()` 不改变输入拓扑；首次原生操作会建立 TMesh 所需的流形连接与一致朝向，可能复制非流形顶点、删除孤立点或调整面朝向。
- 数组必须非空且形状为 (N, 3)/(M, 3)，坐标有限，面索引为有效整数且三角形索引互异。输入和导出数组彼此独立。
- Python 不再管理网格 ID，也不再暴露文件读写和通用法向翻转接口。文件读写由调用方负责。
- 原生操作保留 GIL：TMesh 使用进程全局状态，不能在同一进程内并行调用。

## 图割优化

```python
import numpy as np
from sindre_bind import gco

edges = np.array([[0,1], [1,2], [2,3]])
weights = np.array([3,10,1])
unary = np.array([[2,8], [7,3], [8,2], [6,4]])
smooth = np.array([[0,1], [1,0]])
labels = gco.cut_general_graph(edges, weights, unary, smooth)
```

整数代价保留原值。浮点代价按一致的定点精度转换：一元代价 `1e5`，边权 `1e3`，
标签平滑代价 `1e2`；边权与平滑代价的乘积与一元代价处于同一尺度。
超出原生安全范围会报错，不会静默归零或溢出。可显式传 `down_weight_factor`，
同时缩小一元代价和边权；默认不自动归一化。

边须满足 `0 <= 起点 < 终点 < 节点数`，权重非负；空边数组合法。
平滑矩阵须对称、非负、对角为零。`expansion` 还要求适合 alpha-expansion 的代价条件；
非度量代价可以选择 `swap`。算法失败会抛异常，不会自动更换算法。

## 加密

```python
from sindre_bind import crypto

crypt = crypto.Crypto('your-explicit-password')
encrypted = crypt.encrypt_memory(b'hello')
assert crypt.decrypt_memory(encrypted) == b'hello'
crypt.encrypt_file('model.onnx', 'model.enc')
crypt.decrypt_file('model.enc', 'model-restored.onnx')
```

使用 `cryptography` 的 AES-256-GCM，Scrypt 派生密钥，每条消息使用随机盐和 nonce。
错误密钥、篡改及截断数据抛 `ValueError`。文件按块处理，认证成功后才原子替换目标；
操作失败保留已有目标文件。输入输出为同一文件（包括硬链接）时拒绝处理。
`is_encrypted_file()` 只检查格式与最小长度，真实性由解密时校验。

**1.1.0 格式不兼容旧 XOR 密文。** 密钥必须显式提供，空密钥不再使用固定默认值。
升级前先用旧版本将自己已有的数据恢复为明文，再使用新版本加密；保留原始备份。
内存和文件接口使用同一新格式，可以相互解密。

## CI/CD

- 推送 `main`、Pull Request、手动运行：构建 Windows 和 manylinux 的 CPython 3.12–3.14 wheels，安装后运行回归测试。
- Linux 额外运行 AddressSanitizer / UndefinedBehaviorSanitizer 检查。
- 源码包单独重新安装、测试，防止发布的 sdist 缺少源码。
- 推送与版本一致的 `v*` 标签：构建测试通过后创建 GitHub Release，附带 wheels 和 sdist。
- PyPI 发布默认关闭。配置 Trusted Publisher、`pypi` 环境及仓库变量 `PYPI_PUBLISH_ENABLED=true` 后启用。

详见 [开发与发布](docs/development.md) 和 [升级说明](docs/migration-1.1.md)。

第三方源码沿用各自文件中的许可声明，见 `src/meshfix` 与 `src/gco/src/GCO_README.TXT`。

## MMGS surface remeshing

```python
from sindre_bind import mmgs
vertices, faces = mmgs.remesh(vertices, faces, hmin=0.05, hmax=0.5, hausd=0.02,
                              feature_angle=30, anisotropic=True)
```

Optional fixed_vertices, feature_edges, required_edges and scalar/tensor metric. Only MMGS is built, no additional Python runtime dependencies. See [build and upstream notes](src/mmgs/UPSTREAM.md).
