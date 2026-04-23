# sindre_bind

Python与C++混合编程库 - 整合高性能C++模块的Python绑定

![Python Version](https://img.shields.io/badge/Python-3.12%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

## 📋 概述

**sindre_bind** 是一个为Python开发者提供高性能C++库访问的Python包。通过pybind11和C扩展，我们将多个强大的C++库集成到Python生态中，同时提供了完善的异常处理机制，防止C++内部异常导致Python程序崩溃。

### 支持的系统和Python版本

- **操作系统**:
  - Windows 10+ (x64)
  - Linux (x64)

- **Python版本**: 3.12+ （强制要求）

> 本库不支持其他操作系统或Python版本。

## 📦 包含的模块

### 1. **meshfix** - 3D网格修复工具

用于修复不规范的3D网格模型，包括：
- 填补孔洞
- 清除自相交面
- 去除退化三角形
- 连接分离的网格成分
- 统一法向方向

**支持格式**: STL, OBJ, PLY, OFF

**核心功能**:
- `mesh_fix()` - 一键修复网格（支持numpy数组和文件）
- `file_fix()` - 直接修复文件
- `load_mesh()` - 加载网格文件
- `save_mesh()` - 保存网格文件
- `Mesh` 上下文管理器 - 自动资源管理

**使用示例**:
```python
from sindre_bind import meshfix
import numpy as np

# 使用numpy数组
vertices = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=np.float64)
faces = np.array([[0,1,2],[0,2,3],[0,3,1],[1,2,3]], dtype=np.int32)

fixed_vertices, fixed_faces = meshfix.mesh_fix(vertices, faces)
print(f"修复后: {fixed_vertices.shape[0]} 顶点, {fixed_faces.shape[0]} 面")

# 使用文件
meshfix.file_fix("input.stl", "output.stl", "stl")

# 使用上下文管理器
with meshfix.Mesh(vertices, faces) as mesh:
    mesh.remove_small_components()
    mesh.fill_holes()
    mesh.clean()
    v_out, f_out = mesh.to_numpy()
```

### 2. **crypto** - 加密模块

提供文件和内存数据的加密/解密功能：

**核心功能**:
- `encrypt_memory()` - 加密内存数据
- `decrypt_memory()` - 解密内存数据
- `encrypt_file()` - 加密文件
- `decrypt_file()` - 解密文件
- `auto_process_file()` - 自动处理文件（根据文件头判断加密/解密）
- `is_encrypted_file()` - 检查文件是否加密

**使用示例**:
```python
from sindre_bind import crypto

# 初始化加密器
crypt = crypto.Crypto("my_secret_key_123")

# 内存加密
raw_data = b"Hello, PyTorch/ONNX test"
encrypted_data = crypt.encrypt_memory(raw_data)
decrypted_data = crypt.decrypt_memory(encrypted_data)
print(f"解密成功: {raw_data == decrypted_data}")

# 文件加密
crypt.auto_process_file("model.pt", "model.pt.enc")
crypt.auto_process_file("model.pt.enc", "model.pt.dec")
```

### 3. **gco** - Graph Cut Optimization

用于图像分割等全局能量最小化问题：

**核心功能**:
- `cut_general_graph()` - 通用图割
- `cut_grid_graph_simple()` - 网格图割（适用于图像）
- `GCO` 类 - 高级图割操作

**使用示例**:
```python
from sindre_bind import gco
import numpy as np

# 网格图割
unary = np.random.rand(100, 100, 2)
pairwise = (1 - np.eye(2)) * 10
labels = gco.cut_grid_graph_simple(unary, pairwise, n_iter=-1)

# 通用图割
edges = np.array([[0, 1], [1, 2], [2, 3]])
edge_weights = np.array([3, 10, 1])
unary = np.array([[2, 8], [7, 3], [8, 2], [6, 4]])
smooth = 1 - np.eye(2)
labels = gco.cut_general_graph(edges, edge_weights, unary, smooth)
```

## 🚀 安装指南

### 从源代码编译

#### 前置需求

- **CMake** >= 3.15
- **Python 3.12** 开发头文件 (`python3.12-dev` 或 `Python 3.12 SDK`)
- **pybind11** (自动通过 pip 安装)
- **NumPy** 1.8.2+ (自动依赖)
- **Visual Studio 2019+** (Windows) 或 **GCC/Clang** (Linux)

#### 编译步骤

1. **克隆或下载项目**

```bash
git clone <repository-url>
cd sindre_bind
```

2. **创建构建目录**

```bash
mkdir build
cd build
```

3. **配置和编译**

**Windows (PowerShell/CMD):**
```bash
cmake -G "Visual Studio 16 2019" -A x64 ..
cmake --build . --config Release
```

**Linux:**
```bash
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build .
```

4. **编译输出**

编译完成后，Python模块将输出到 `outputs/sindre_bind/` 目录：
- `crypto.cp312-win_amd64.pyd` (Windows) 或 `crypto.cpython-312-x86_64-linux-gnu.so` (Linux)
- `gco.cp312-win_amd64.pyd` (Windows) 或 `gco.cpython-312-x86_64-linux-gnu.so` (Linux)
- `meshfix.cp312-win_amd64.pyd` (Windows) 或 `meshfix.cpython-312-x86_64-linux-gnu.so` (Linux)

### 从PyPI安装

```bash
pip install sindre_bind
```

## 💻 使用示例

### 基本使用

```python
import sindre_bind

# 显示包信息
print("版本:", sindre_bind.__version__)
print("可用模块:", sindre_bind.__all__)

# 导入具体模块
from sindre_bind import crypto, gco, meshfix
```

### 完整示例

#### MeshFix 完整示例

```python
from sindre_bind import meshfix
import numpy as np
import os

# 创建测试网格
vertices = np.array([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]
], dtype=np.float64)
faces = np.array([
    [0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]
], dtype=np.int32)

print("原始网格:")
print(f"顶点: {vertices.shape[0]}")
print(f"面: {faces.shape[0]}")

# 修复网格
print("\n修复网格...")
try:
    fixed_vertices, fixed_faces = meshfix.mesh_fix(vertices, faces)
    print("修复成功!")
    print(f"修复后顶点: {fixed_vertices.shape[0]}")
    print(f"修复后面: {fixed_faces.shape[0]}")
except Exception as e:
    print(f"修复失败: {e}")

# 测试文件操作
test_file = "test_mesh.ply"
output_file = "fixed_mesh.ply"

try:
    # 保存测试文件
    meshfix.save_mesh(vertices, faces, test_file, "ply")
    print(f"\n保存测试文件: {test_file}")
    
    # 修复文件
    status = meshfix.file_fix(test_file, output_file, "ply")
    print(f"修复文件状态: {status}")
    
    # 清理
    if os.path.exists(test_file):
        os.remove(test_file)
    if os.path.exists(output_file):
        os.remove(output_file)
        
except Exception as e:
    print(f"文件操作失败: {e}")
```

#### Crypto 完整示例

```python
from sindre_bind import crypto
import os
import tempfile

# 初始化加密器
key = "my_secure_key_2026"
crypt = crypto.Crypto(key)

print("测试内存加密...")
# 测试内存加密
raw_data = b"Sensitive data for encryption test"
encrypted = crypt.encrypt_memory(raw_data)
decrypted = crypt.decrypt_memory(encrypted)
print(f"加密前长度: {len(raw_data)} 字节")
print(f"加密后长度: {len(encrypted)} 字节")
print(f"解密成功: {raw_data == decrypted}")

print("\n测试文件加密...")
# 测试文件加密
with tempfile.NamedTemporaryFile(delete=False, suffix='.txt') as f:
    f.write(b"Test file content for encryption")
    test_file = f.name

encrypted_file = test_file + ".enc"
decrypted_file = test_file + ".dec"

try:
    # 加密文件
    crypt.encrypt_file(test_file, encrypted_file)
    print(f"加密文件: {encrypted_file}")
    
    # 检查是否加密
    is_encrypted = crypt.is_encrypted_file(encrypted_file)
    print(f"文件已加密: {is_encrypted}")
    
    # 解密文件
    crypt.decrypt_file(encrypted_file, decrypted_file)
    print(f"解密文件: {decrypted_file}")
    
    # 验证
    with open(test_file, 'rb') as f1, open(decrypted_file, 'rb') as f2:
        original = f1.read()
        decrypted = f2.read()
        print(f"文件解密成功: {original == decrypted}")
        
finally:
    # 清理
    for f in [test_file, encrypted_file, decrypted_file]:
        if os.path.exists(f):
            os.remove(f)
```

#### GCO 完整示例

```python
from sindre_bind import gco
import numpy as np
import matplotlib.pyplot as plt

print("测试网格图割...")
# 创建测试数据
height, width = 100, 100

# 创建带有噪声的标签
annot = np.zeros((height, width))
annot[:, 60:] = 1
annot[15:65, 35:85] = 2

# 添加噪声
np.random.seed(0)
noise = annot + np.random.randn(*annot.shape) * 0.5

# 创建一元势能
unary = np.tile(noise[:, :, np.newaxis], [1, 1, 3])
for i in range(3):
    unary[:, :, i] = np.abs(unary[:, :, i] - i)

# 创建二元势能
pairwise = (1 - np.eye(3)) * 10

# 执行图割
labels = gco.cut_grid_graph_simple(unary, pairwise, n_iter=-1)

print("图割完成!")
print(f"标签形状: {labels.shape}")
print(f"唯一标签: {np.unique(labels)}")

# 可视化结果
plt.figure(figsize=(12, 4))
plt.subplot(131)
plt.title("原始噪声")
plt.imshow(noise, cmap='gray')
plt.subplot(132)
plt.title("真实标签")
plt.imshow(annot, interpolation='nearest')
plt.subplot(133)
plt.title("图割结果")
plt.imshow(labels.reshape(height, width), interpolation='nearest')
plt.tight_layout()
plt.savefig("gco_result.png")
print("结果已保存到 gco_result.png")
```

## 🔒 异常处理

所有C++调用都经过异常包装，确保：

1. **参数验证** - 无效的输入参数会抛出 `ValueError`
2. **运行时异常** - C++异常会转换为 `RuntimeError`
3. **未知异常** - 未预期的异常会被安全捕获

**异常类型表**:

| 异常类型 | 触发原因 | 示例 |
|---------|---------|------|
| `ValueError` | 参数无效 | 空文件名、无效密钥、数组形状错误 |
| `RuntimeError` | C++运行时错误 | 文件打开失败、内存不足、处理错误 |
| `ImportError` | 模块加载失败 | C++库未编译、版本不匹配 |

**异常处理示例**:

```python
from sindre_bind import meshfix

try:
    # 测试空文件名
    meshfix.file_fix("", "output.stl", "stl")
except ValueError as e:
    print(f"参数错误: {e}")
except RuntimeError as e:
    print(f"执行失败: {e}")
except Exception as e:
    print(f"其他错误: {e}")
```

## 📂 项目结构

```
sindre_bind/
├── CMakeLists.txt              # 主CMake配置
├── README.md                   # 本文件
├── COMPLETION.md               # 项目完成总结
├── GUIDE.md                    # 详细使用指南
├── setup.py                    # Python包配置
├── pyproject.toml              # 项目配置文件
├── include/
│   └── exception_wrapper.h     # 异常处理头文件
├── src/
│   ├── crypto/                 # 加密模块
│   │   ├── include/            # 头文件
│   │   ├── src/                # 源代码
│   │   ├── CMakeLists.txt      # 模块CMake配置
│   │   └── wrapper.cpp         # pybind11绑定
│   ├── gco/                    # 图割优化模块
│   │   ├── src/                # 源代码
│   │   ├── CMakeLists.txt      # 模块CMake配置
│   │   └── wrapper.cpp         # pybind11绑定
│   └── meshfix/                # 网格修复模块
│       ├── include/            # 头文件
│       ├── src/                # 源代码
│       ├── CMakeLists.txt      # 模块CMake配置
│       └── wrapper.cpp         # pybind11绑定
├── outputs/
│   └── sindre_bind/            # 编译输出目录
│       ├── __init__.py         # Python包初始化
│       ├── crypto/             # 加密模块
│       ├── gco/                # 图割模块
│       └── meshfix/            # 网格修复模块
├── scripts/
│   ├── build.sh                # Linux编译脚本
│   ├── build.bat               # Windows编译脚本
│   └── upload_pypi.py          # PyPI上传脚本
└── test/                       # 测试目录
    ├── test_crypto.py          # 加密模块测试
    ├── test_gco.py             # 图割模块测试
    └── test_meshfix.py         # 网格修复测试
```

## 🛠️ 开发和编译

### 一键编译（推荐）

**Linux/macOS:**
```bash
bash scripts/build.sh
```

**Windows (PowerShell):**
```powershell
.\scripts\build.bat
```

### 手动编译

```bash
# 创建构建目录
mkdir -p build && cd build

# 配置
cmake -DCMAKE_BUILD_TYPE=Release ..

# 编译
cmake --build . --config Release

# 编译输出到 outputs/sindre_bind/
```

### 编译选项

| 选项 | 描述 | 示例 |
|------|------|------|
| `MESHFIX_SOURCE_DIR` | MeshFix源代码路径 | `-DMESHFIX_SOURCE_DIR=/path/to/meshfix` |
| `AI_CRYPTO_SOURCE_DIR` | AI_Crypto源代码路径 | `-DAI_CRYPTO_SOURCE_DIR=/path/to/ai_crypto` |
| `CMAKE_BUILD_TYPE` | 构建类型 | `-DCMAKE_BUILD_TYPE=Release` |
| `Python3_EXECUTABLE` | Python可执行文件路径 | `-DPython3_EXECUTABLE=/usr/bin/python3.12` |

## 📤 发布到PyPI

### 准备

1. **安装必要工具**:
   ```bash
   pip install build twine
   ```

2. **配置PyPI凭证**:
   创建 `~/.pypirc` 文件（Linux/macOS）或 `%APPDATA%\pip\pip.ini`（Windows）

### 上传

**测试版本（测试PyPI）:**
```bash
python scripts/upload_pypi.py test
```

**正式版本（PyPI）:**
```bash
python scripts/upload_pypi.py
```

### 验证发布

**测试版本:**
```bash
pip install -i https://test.pypi.org/simple/ sindre_bind
```

**正式版本:**
```bash
pip install sindre_bind
```

## 🧪 测试

### 运行测试

```bash
# 进入测试目录
cd outputs/test

# 运行所有测试
python test_crypto.py
python test_gco.py
python test_meshfix.py
```

### 测试内容

| 测试文件 | 测试内容 |
|---------|---------|
| `test_crypto.py` | 内存加密、文件加密、边界情况 |
| `test_gco.py` | 图割算法、网格图割、能量计算 |
| `test_meshfix.py` | 网格修复、文件操作、边界情况 |

## 📝 故障排除

### 编译错误

| 问题 | 解决方案 |
|------|--------|
| `python3.12` 未找到 | 安装 Python 3.12 或设置 `PYTHON_EXECUTABLE` |
| `pybind11` 未找到 | 运行 `pip install pybind11` |
| `NumPy` 版本不匹配 | 运行 `pip install 'numpy>=1.8.2'` |
| 源代码路径错误 | 使用 `-DMESHFIX_SOURCE_DIR=...` 指定路径 |
| 编译器错误 | 确保安装了 Visual Studio 2019+ (Windows) 或 GCC 7+ (Linux) |

### 导入错误

```python
>>> import sindre_bind
警告: 无法导入模块 'meshfix'
```

**解决步骤:**
1. 确认编译已完成: `ls outputs/sindre_bind/`
2. 确认Python版本: `python --version`（应为 3.12+）
3. 检查模块文件是否存在: `ls outputs/sindre_bind/meshfix/`
4. 重新编译: `cd build && cmake --build .`
5. 检查Python路径: `echo $PYTHONPATH` (Linux) 或 `echo %PYTHONPATH%` (Windows)

### 运行时错误

| 错误信息 | 可能原因 | 解决方案 |
|---------|---------|--------|
| `无效的网格ID` | 网格对象已被释放 | 使用 `Mesh` 上下文管理器或确保正确调用 `release_mesh()` |
| `无法打开文件` | 文件不存在或权限不足 | 检查文件路径和权限 |
| `内存不足` | 网格太大 | 处理较小的网格或增加内存 |
| `无效的顶点索引` | 面数组中包含无效索引 | 检查面数组的顶点索引范围 |

## 🚀 性能优化

### 编译优化

```bash
# 启用O3优化
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-O3" ..

# 并行编译
cmake --build . --parallel 4
```

### 运行时优化

1. **内存管理**:
   - 使用 `Mesh` 上下文管理器自动释放资源
   - 对于大型网格，考虑分块处理

2. **算法选择**:
   - GCO模块：对于简单问题使用 `swap` 算法，复杂问题使用 `expansion` 算法
   - MeshFix：根据网格复杂度调整修复参数

3. **数据传递**:
   - 使用NumPy数组直接传递数据，避免不必要的拷贝
   - 对于大型文件，考虑使用内存映射

## 📄 许可证

MIT License

## 👨‍💼 作者

- **Sindre** - yx@mviai.com

## 🤝 贡献

欢迎提交问题和改进建议！

### 贡献步骤

1. **Fork** 本仓库
2. **创建** 功能分支
3. **提交** 更改
4. **推送** 到分支
5. **创建** Pull Request

### 代码规范

- 遵循 C++17 标准
- Python 代码遵循 PEP 8 规范
- 提交前运行测试
- 添加适当的文档字符串

## ⚠️ 免责声明

本库提供的C++模块可能包含第三方代码，请查看各模块的许可证。使用本库生成的输出数据时，请遵守所有适用的法律和许可协议。

---

**最后更新**: 2026年4月23日
**版本**: 1.0.0