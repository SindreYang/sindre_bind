"""检查 PyPI 上传目录只包含完整的 Linux 与 Windows Wheel。"""
from pathlib import Path
import sys


SUPPORTED_PYTHON_TAGS = ("cp312", "cp313", "cp314")
EXPECTED_WHEEL_COUNT = len(SUPPORTED_PYTHON_TAGS) * 2


def validate_wheel_payload(directory):
    """验证 PyPI 上传目录只包含预期的六个平台 Wheel。

    Args:
        directory: 下载后的 PyPI 发布产物目录。

    Returns:
        已验证的 Wheel 文件路径列表。

    Raises:
        ValueError: 目录缺失、包含非 Wheel 文件或平台 Wheel 不完整时抛出。
    """
    payload_dir = Path(directory)
    if not payload_dir.is_dir():
        raise ValueError(f"PyPI 发布目录不存在：{payload_dir}")

    entries = sorted(payload_dir.iterdir())
    invalid_entries = [path.name for path in entries if not path.is_file() or path.suffix != ".whl"]
    if invalid_entries:
        raise ValueError(
            "PyPI 上传目录只允许 .whl 文件，发现其他产物："
            + ", ".join(invalid_entries)
        )

    wheels = [path for path in entries if path.is_file()]
    if len(wheels) != EXPECTED_WHEEL_COUNT:
        raise ValueError(
            f"预期 {EXPECTED_WHEEL_COUNT} 个平台 Wheel，实际发现 {len(wheels)} 个："
            + ", ".join(path.name for path in wheels)
        )

    wheel_names = [path.name for path in wheels]
    for python_tag in SUPPORTED_PYTHON_TAGS:
        linux = [
            name for name in wheel_names
            if name.startswith("sindre_bind-")
            and f"-{python_tag}-{python_tag}-" in name
            and "manylinux" in name
        ]
        windows = [
            name for name in wheel_names
            if name.startswith("sindre_bind-")
            and f"-{python_tag}-{python_tag}-win_amd64.whl" in name
        ]
        if len(linux) != 1:
            raise ValueError(f"{python_tag} Linux manylinux Wheel 缺失或重复：{linux}")
        if len(windows) != 1:
            raise ValueError(f"{python_tag} Windows win_amd64 Wheel 缺失或重复：{windows}")

    return wheels


def main():
    """执行命令行 Wheel 产物检查。"""
    if len(sys.argv) != 2:
        raise SystemExit("用法：python scripts/check_pypi_wheels.py <发布目录>")
    try:
        wheels = validate_wheel_payload(sys.argv[1])
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f"PyPI Wheel 检查通过：{len(wheels)} 个 Linux/Windows Wheel")


if __name__ == "__main__":
    main()
