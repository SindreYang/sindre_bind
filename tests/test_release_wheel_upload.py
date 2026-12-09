"""测试 PyPI 发布产物过滤，确保源码包不会进入上传目录。"""
from pathlib import Path
from runpy import run_path

import pytest

# 使用测试文件的绝对路径加载发布脚本，不依赖当前工作目录或 PYTHONPATH。
validate_wheel_payload = run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "check_pypi_wheels.py")
)["validate_wheel_payload"]


def create_expected_wheels(directory):
    """创建当前发布矩阵要求的六个平台 Wheel 样例。

    Args:
        directory: 用于创建 Wheel 样例的临时目录。
    """
    for python_tag in ("cp312", "cp313", "cp314"):
        (directory / (
            f"sindre_bind-2.0.0-{python_tag}-{python_tag}-"
            "manylinux_2_28_x86_64.whl"
        )).touch()
        (directory / (
            f"sindre_bind-2.0.0-{python_tag}-{python_tag}-win_amd64.whl"
        )).touch()


def test_accepts_all_expected_platform_wheels(tmp_path):
    """六个 Linux/Windows Wheel 齐全时允许上传。

    Args:
        tmp_path: pytest 提供的临时发布目录。
    """
    create_expected_wheels(tmp_path)

    wheels = validate_wheel_payload(tmp_path)

    assert len(wheels) == 6


def test_rejects_source_distribution(tmp_path):
    """目录中出现源码包时必须阻止 PyPI 上传。

    Args:
        tmp_path: pytest 提供的临时发布目录。
    """
    create_expected_wheels(tmp_path)
    (tmp_path / "sindre_bind-2.0.0.tar.gz").touch()

    with pytest.raises(ValueError, match="只允许 .whl"):
        validate_wheel_payload(tmp_path)


def test_rejects_missing_platform_wheel(tmp_path):
    """缺少任意 Python 或平台 Wheel 时必须阻止上传。

    Args:
        tmp_path: pytest 提供的临时发布目录。
    """
    create_expected_wheels(tmp_path)
    (tmp_path / "sindre_bind-2.0.0-cp313-cp313-win_amd64.whl").unlink()

    with pytest.raises(ValueError, match="预期 6 个平台 Wheel"):
        validate_wheel_payload(tmp_path)


def test_rejects_unexpected_wheel(tmp_path):
    """出现矩阵之外的额外 Wheel 时必须阻止上传。

    Args:
        tmp_path: pytest 提供的临时发布目录。
    """
    create_expected_wheels(tmp_path)
    (tmp_path / "sindre_bind-2.0.0-cp312-cp312-win32.whl").touch()

    with pytest.raises(ValueError, match="预期 6 个平台 Wheel"):
        validate_wheel_payload(tmp_path)
