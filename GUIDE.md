# sindre_bind 项目使用指南

本文档提供了完整的项目编译、使用和维护指南。

## 📁 项目结构

```
sindre_bind/
├── CMakeLists.txt              # 主CMake构建配置
├── README.md                   # 项目说明文档
├── GUIDE.md                    # 本指南
├── setup.py                    # Python包setup脚本（PyPI发布用）
├── pyproject.toml              # 项目配置文件
├── test_import.py              # 基本导入测试脚本
├── include/
│   └── exception_wrapper.h     # C++异常处理头文件
├── src/
│   ├── gco/                    # Graph Cut Optimization 模块
│   │   ├── CMakeLists.txt
│   │   └── src/
│   │       ├── gco/           # CGO C语言包装
│   │       └── gco_cpp/       # 核心GCO库代码
│   ├── MeshFix/                # 网格修复模块
│   │   ├── CMakeLists.txt
│   │   ├── src/
│   │   │   └── example.cpp    # pybind11绑定（带异常处理）
│   │   └── py/
│   └── pybind_ai_crypto/       # AI密码学模块
│       ├── CMakeLists.txt
│       ├── src/
│       │   └── test.cpp       # pybind11绑定（带异常处理）
│       ├── py/
│       └── test/
├── outputs/
│   └── sindre_bind/
│       ├── __init__.py         # Python包初始化（用户API）
│       ├── PyMeshFix.pyd/.so   # 编译生成
│       ├── PyAICrypto.pyd/.so  # 编译生成
│       └── PyGCO.pyd/.so       # 编译生成
├── scripts/
│   ├── build.sh                # Linux/macOS 一键编译脚本
│   ├── build.bat               # Windows 一键编译脚本
│   └── upload_pypi.py          # PyPI上传脚本
└── cmake-build-debug/          # CMake临时构建目录
```

## 🔧 编译配置

### 系统要求

| 组件 | 要求 | 备注 |
|------|------|------|
| Python | 3.12+ | 必须 |
| CMake | 3.15+ | 必须 |
| 编译器 | MSVC 2019+ / GCC 7+ | 必须 |
| NumPy | 1.8.2+ | 必须 |
| pybind11 | 2.6.0+ | 必须 |

### 编译步骤

#### 方法1：使用编译脚本（推荐）

**Windows (PowerShell):**
```powershell
.\scripts\build.bat
```

**Linux/macOS:**
```bash
bash scripts/build.sh
```

#### 方法2：手动编译

```bash
# 创建和进入构建目录
mkdir build && cd build

# 配置CMake
cmake -DCMAKE_BUILD_TYPE=Release ..

# 编译
cmake --build . --config Release
```

### 编译配置选项

#### 添加MeshFix源代码

如果有MeshFix源代码，在编译时指定路径：

```bash
cmake -DMESHFIX_SOURCE_DIR=/path/to/meshfix/source -B build
```

目录结构应为：
```
meshfix_source/
├── src/
│   ├── Algorithms/
│   ├── Kernel/
│   └── TMesh/
└── include/
    ├── Kernel/
    └── TMesh/
```

#### 添加AI_Crypto源代码

```bash
cmake -DAI_CRYPTO_SOURCE_DIR=/path/to/ai_crypto/source -B build
```

## 📦 输出文件

编译完成后，以下文件将生成到 `outputs/sindre_bind/`：

| 文件 | 平台 | 说明 |
|------|------|------|
| `PyMeshFix.so` | Linux/macOS | MeshFix Python模块 |
| `PyMeshFix.pyd` | Windows | MeshFix Python模块 |
| `PyAICrypto.so` | Linux/macOS | AI密码学 Python模块 |
| `PyAICrypto.pyd` | Windows | AI密码学 Python模块 |
| `PyGCO.so` | Linux/macOS | GCO Python模块 |
| `PyGCO.pyd` | Windows | GCO Python模块 |
| `__init__.py` | 所有 | Python包初始化文件 |

## 🐍 Python API 使用

### 1. 导入包

```python
import sys
sys.path.insert(0, 'path/to/outputs')
import sindre_bind
```

或安装后直接导入：
```python
import sindre_bind
```

### 2. 显示信息

```python
# 显示包的版本和可用模块
sindre_bind.show_info()

# 获取可用模块
modules = sindre_bind.get_available_modules()
print(modules)  # {'PyMeshFix': True, 'PyAICrypto': False, 'PyGCO': True}
```

### 3. MeshFix 使用

```python
from sindre_bind import MeshFix

try:
    result = MeshFix.mesh_fix("input.stl", "output.stl", "stl")
    print(f"修复完成: {result}")
except ValueError as e:
    print(f"参数错误: {e}")
except RuntimeError as e:
    print(f"处理错误: {e}")
```

### 4. AICrypto 使用

```python
from sindre_bind import AICrypto

try:
    # 加密
    data = b"sensitive information"
    key = "my_secret_key_123"
    encrypted = AICrypto.convert(data, key)
    print(f"加密后大小: {len(encrypted)} 字节")
    
    # 解密（使用相同密钥）
    decrypted = AICrypto.convert(encrypted, key)
    print(f"解密正确: {decrypted == data}")
    
except ValueError as e:
    print(f"无效密钥或数据: {e}")
except RuntimeError as e:
    print(f"处理失败: {e}")
```

## ✅ 异常处理

所有C++调用都经过异常包装。异常类型：

| 异常类型 | 原因 | 处理 |
|---------|------|------|
| `ValueError` | 参数无效 | 检查输入参数 |
| `RuntimeError` | C++运行时错误 | 查看错误消息 |
| `ImportError` | 模块未加载 | 重新编译 |
| `AttributeError` | 函数不存在 | 检查API版本 |

示例：
```python
try:
    MeshFix.mesh_fix("", "out.stl", "stl")
except ValueError as e:
    print(f"参数验证失败: {e}")
except RuntimeError as e:
    print(f"网格处理失败: {e}")
```

## 📤 发布到PyPI

### 前置准备

1. **在PyPI注册账户**
   - 正式版: https://pypi.org/account/register/
   - 测试版: https://test.pypi.org/account/register/

2. **创建API Token**
   - 登录PyPI账户
   - 进入账户设置 → API tokens
   - 创建新token

3. **配置 ~/.pypirc**

   **Linux/macOS:**
   ```
   ~/.pypirc
   ```
   
   **Windows:**
   ```
   %APPDATA%\pip\pip.ini
   ```
   
   内容：
   ```ini
   [distutils]
   index-servers =
       pypi
       testpypi
   
   [pypi]
   repository = https://upload.pypi.org/legacy/
   username = __token__
   password = pypi-AgE...
   
   [testpypi]
   repository = https://test.pypi.org/legacy/
   username = __token__
   password = pypi-AgE...
   ```

### 上传步骤

#### 方法1：使用Python脚本（推荐）

**测试上传:**
```bash
python scripts/upload_pypi.py test
```

**正式上传:**
```bash
python scripts/upload_pypi.py
```

#### 方法2：手动上传

```bash
# 安装必要工具
pip install build twine

# 构建包
python -m build

# 上传到测试PyPI
twine upload --repository testpypi dist/*

# 上传到正式PyPI
twine upload dist/*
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

### 运行导入测试

```bash
python test_import.py
```

这会检查：
- 包的基本导入
- 版本信息
- 可用模块列表
- 模块类接口

### 创建自定义测试

示例测试文件 (`test_custom.py`):

```python
import sys
sys.path.insert(0, 'outputs')
import sindre_bind

def test_import():
    """测试基本导入"""
    assert sindre_bind.version() == "1.0.0"
    print("✓ 版本检查通过")

def test_available_modules():
    """测试模块列表"""
    modules = sindre_bind.get_available_modules()
    assert isinstance(modules, dict)
    print(f"✓ 找到 {len(modules)} 个模块")

if __name__ == "__main__":
    test_import()
    test_available_modules()
    print("\n所有测试通过！")
```

运行：
```bash
python test_custom.py
```

## 🔍 常见问题

### Q: 编译时找不到Python3.12

**A:** 
```bash
# 显式指定Python路径
cmake -DPython3_EXECUTABLE=/usr/bin/python3.12 -B build
```

### Q: 编译时pybind11找不到

**A:**
```bash
pip install pybind11
```

### Q: 导入时模块加载失败

**A:**
1. 检查编译是否成功: `ls outputs/sindre_bind/`
2. 确认Python版本: `python --version` (应为3.12+)
3. 重新编译: `cd build && cmake --build .`

### Q: 如何清理构建文件？

**A:**
```bash
# 删除构建目录
rm -rf build

# 删除CMake缓存
rm -f CMakeCache.txt

# 重新编译
mkdir build && cd build && cmake .. && cmake --build .
```

## 📝 代码审查检查表

在提交代码前，确保：

- [ ] 所有C++函数都有try-catch异常处理
- [ ] Python绑定函数有完整的文档字符串
- [ ] 参数验证检查
- [ ] 使用类型提示（Python函数）
- [ ] 编译无警告

## 🚀 性能优化建议

1. **编译优化**
   ```bash
   cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-O3" -B build
   ```

2. **内存管理**
   - 避免不必要的数据拷贝
   - 使用NumPy数组传递大数据

3. **并行编译**
   ```bash
   cmake --build . --parallel 4
   ```

## 📞 支持和反馈

- 文档: 见 README.md
- 问题反馈: 在GitHub上提交issue
- 贡献: 欢迎pull requests

---

**最后更新**: 2026年4月21日
