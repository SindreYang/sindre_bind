#!/bin/bash
# ============================================================================
# sindre_bind - 一键编译脚本 (Linux/macOS)
# ============================================================================

set -e

echo "========================================"
echo "sindre_bind - 编译脚本"
echo "========================================"
echo ""

# 获取脚本所在目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "[1/4] 检查环境..."

# 检查CMake
if ! command -v cmake &> /dev/null; then
    echo "❌ CMake未安装，请先安装CMake >= 3.15"
    exit 1
fi
echo "✓ CMake: $(cmake --version | head -n 1)"

# 检查Python 3.12
if ! command -v python3.12 &> /dev/null; then
    echo "⚠ 警告: python3.12未找到，尝试使用python3..."
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version)
        echo "✓ Python: $PYTHON_VERSION"
        if [[ ! "$PYTHON_VERSION" =~ "3.12" ]]; then
            echo "❌ 警告: 要求Python 3.12+，但找到 $PYTHON_VERSION"
        fi
    else
        echo "❌ Python 3 未安装"
        exit 1
    fi
else
    echo "✓ Python: $(python3.12 --version)"
fi

# 检查pybind11
echo "[2/4] 检查依赖..."
if ! python3 -c "import pybind11" 2>/dev/null; then
    echo "⚠ pybind11未安装，正在安装..."
    python3 -m pip install pybind11 -q
fi
echo "✓ pybind11已安装"

# 检查NumPy
if ! python3 -c "import numpy" 2>/dev/null; then
    echo "⚠ NumPy未安装，正在安装..."
    python3 -m pip install 'numpy>=1.8.2' -q
fi
echo "✓ NumPy已安装"

echo ""
echo "[3/4] 构建项目..."
cd "$PROJECT_ROOT"

# 创建或清理build目录
if [ -d "build" ]; then
    echo "  清理旧的build目录..."
    rm -rf build
fi

mkdir -p build
cd build

# 配置
echo "  配置CMake..."
cmake -DCMAKE_BUILD_TYPE=Release ..

# 编译
echo "  编译..."
cmake --build . --config Release

echo ""
echo "[4/4] 编译完成"
echo "========================================"
echo "✓ 编译成功！"
echo ""
echo "输出文件位置:"
ls -lh "$PROJECT_ROOT/outputs/sindre_bind/" 2>/dev/null || echo "⚠ 输出目录还不存在"
echo ""
echo "测试安装:"
echo "  cd $PROJECT_ROOT"
echo "  python3 -c \"import sys; sys.path.insert(0, 'outputs'); import sindre_bind; sindre_bind.show_info()\""
echo "========================================"
