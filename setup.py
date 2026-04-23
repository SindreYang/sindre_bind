"""
setup.py for sindre_bind

This setup script handles the installation of pre-compiled sindre_bind modules.
The C++ extensions are expected to be pre-built and located in outputs/sindre_bind/.

Usage:
    pip install .
    pip install -e .  (development mode)
    python setup.py bdist_wheel
    twine upload dist/*
"""

from setuptools import setup, find_packages
from pathlib import Path

# 获取项目根目录
here = Path(__file__).resolve().parent

# 读取README用作长描述
long_description = (here / "README.md").read_text(encoding="utf-8")

# 读取版本
version = "1.0.0"

setup(
    name="sindre_bind",
    version=version,
    description="Python与C++混合编程库 - 整合高性能C++模块的Python绑定",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Sindre",
    author_email="yx@mviai.com",
    url="https://github.com/sindre/sindre_bind",
    project_urls={
        "Bug Tracker": "https://github.com/sindre/sindre_bind/issues",
        "Documentation": "https://github.com/sindre/sindre_bind#readme",
        "Source Code": "https://github.com/sindre/sindre_bind",
    },
    packages=find_packages(where="outputs"),
    package_dir={"": "outputs"},
    include_package_data=True,
    python_requires=">=3.12",
    install_requires=[
        "numpy>=1.24.2",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
        "Topic :: Scientific/Engineering",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    keywords="C++ Python binding pybind11 MeshFix GCO optimization",
    zip_safe=False,
)
