@echo off
rem Windows 本地构建、安装及回归测试。
setlocal
cd /d "%~dp0.."
if not defined PYTHON set "PYTHON=python"
%PYTHON% -m pip install ".[test]"
if errorlevel 1 exit /b 1
%PYTHON% -m pytest tests -q
if errorlevel 1 exit /b 1
