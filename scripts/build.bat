@echo off
REM ============================================================================
REM sindre_bind - 一键编译脚本 (Windows)
REM ============================================================================

setlocal enabledelayedexpansion

echo.
echo ========================================
echo sindre_bind - 编译脚本 (Windows)
echo ========================================
echo.

REM 获取脚本所在目录
for /f "delims=" %%i in ('cd') do set PROJECT_ROOT=%%~dpi..

echo [1/4] 检查环境...

REM 检查CMake
where cmake >nul 2>nul
if errorlevel 1 (
    echo.
    echo [ERROR] CMake未安装或未在PATH中
    echo 请从 https://cmake.org 下载安装CMake 3.15+
    exit /b 1
)
echo [OK] CMake已找到

REM 检查Python 3.12
where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo [ERROR] Python未安装或未在PATH中
    echo 请从 https://www.python.org 下载安装Python 3.12+
    exit /b 1
)

for /f "tokens=*" %%i in ('python --version') do set PYTHON_VER=%%i
echo [OK] Python: %PYTHON_VER%

REM 检查Python版本是否为3.12+
python -c "import sys; exit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>nul
if errorlevel 1 (
    echo.
    echo [WARN] 检测到Python版本不是3.12+
    echo 仍尝试编译，但可能失败
)

echo.
echo [2/4] 检查依赖...

REM 安装pybind11
python -c "import pybind11" >nul 2>nul
if errorlevel 1 (
    echo [INFO] 正在安装pybind11...
    python -m pip install pybind11 -q
)
echo [OK] pybind11已安装

REM 检查NumPy
python -c "import numpy" >nul 2>nul
if errorlevel 1 (
    echo [INFO] 正在安装NumPy...
    python -m pip install "numpy>=1.8.2" -q
)
echo [OK] NumPy已安装

echo.
echo [3/4] 构建项目...
cd /d "%PROJECT_ROOT%"

REM 清理旧的build目录
if exist "build" (
    echo [INFO] 清理旧的build目录...
    rmdir /s /q build
)

mkdir build
cd /d "%PROJECT_ROOT%\build"

REM 配置 - 自动检测Visual Studio版本
echo [INFO] 配置CMake...
cmake -G "Visual Studio 16 2019" -A x64 -DCMAKE_BUILD_TYPE=Release ..
if errorlevel 1 (
    echo [INFO] 尝试其他Visual Studio版本...
    cmake -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release ..
)

REM 编译
echo [INFO] 编译项目...
cmake --build . --config Release

echo.
echo [4/4] 完成
echo ========================================
if exist "%PROJECT_ROOT%\outputs\sindre_bind" (
    echo [OK] 编译成功！
    echo.
    echo 输出文件位置:
    dir /b "%PROJECT_ROOT%\outputs\sindre_bind"
) else (
    echo [WARN] 输出目录未找到
)

echo.
echo 测试导入:
echo   python -c "import sys; sys.path.insert(0, 'outputs'); import sindre_bind; sindre_bind.show_info()"
echo.
echo ========================================

pause
