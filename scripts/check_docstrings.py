"""检查维护代码的中文文件头、函数与类文档，以及 Python 实现是否意外改变。"""

import argparse
import ast
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CHINESE = re.compile(r"[\u3400-\u9fff]")
EXCLUDED = (
    "/vendor/", "/third_party/", "/third-party/", "/upstream/",
    "src/geometry/meshfix/src/", "src/geometry/meshfix/include/", "src/optimization/gco/src/",
)


def tracked_files():
    """枚举 Git 跟踪的自行维护文件。

    Returns:
        排除第三方目录的相对路径列表。
    """
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return [
        Path(name)
        for name in raw.decode("utf-8").split("\0")
        if name and not any(part in name for part in EXCLUDED)
    ]


def embedded_scripts(tree):
    """识别测试中的独立 Python 子进程脚本。

    Args:
        tree: Python 语法树。

    Returns:
        含具名函数定义的字符串节点和对应语法树。
    """
    scripts = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.search(r"(?m)^def [A-Za-z_]\w*\(", node.value):
                try:
                    parsed = ast.parse(node.value)
                except SyntaxError:
                    continue
                scripts.append((node, parsed))
    return scripts


def strip_docstrings(tree):
    """移除 AST 的文档字符串，保留其他语义节点。

    Args:
        tree: Python 语法树。

    Returns:
        用于比较的无位置属性 AST 表示。
    """
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if ast.get_docstring(node, clean=False) is not None:
                del node.body[0]
    # 将独立子进程脚本也按语法树比较，允许补齐其文档字符串。
    for node, parsed in embedded_scripts(tree):
        node.value = strip_docstrings(parsed)
    return ast.dump(tree, include_attributes=False)


def check_python(path, source, baseline=None):
    """检查 Python 文件、所有具名函数和类的中文 docstring。

    Args:
        path: 相对文件路径。
        source: 当前源码。
        baseline: 可选基线源码，仅允许文档和注释差异。

    Returns:
        检查节点数量和错误消息列表。
    """
    tree = ast.parse(source, filename=str(path))
    errors = []
    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        count += 1
        doc = ast.get_docstring(node) or ""
        location = f"{path}:{getattr(node, 'lineno', 1)}"
        if not CHINESE.search(doc):
            errors.append(f"{location}: 缺少中文文档")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
            if args.vararg:
                names.append(args.vararg.arg)
            if args.kwarg:
                names.append(args.kwarg.arg)
            names = [n for n in names if n not in {"self", "cls"}]
            if names and ("Args:" not in doc or any(
                not re.search(r"(?m)^\s*\*{0,2}" + re.escape(n) + r"\s*(?:\([^\n]*\))?\s*:", doc)
                for n in names
            )):
                errors.append(f"{location}: Args 未覆盖真实参数 {names}")
    for node, _ in embedded_scripts(tree):
        nested_count, nested_errors = check_python(f"{path}:{node.lineno}:子进程脚本", node.value)
        count += nested_count
        errors.extend(nested_errors)
    if baseline is not None and strip_docstrings(tree) != strip_docstrings(ast.parse(baseline)):
        errors.append(f"{path}: 除注释和文档字符串外还存在 AST 变化")
    return count, errors


def check_header(path, source):
    """检查支持注释的非 Python 文件的中文文件头。

    Args:
        path: 文件路径。
        source: 文件内容。

    Returns:
        文件是否具有中文头注释。
    """
    for line in source.splitlines()[:12]:
        line = line.strip()
        if line.startswith(("//", "/*", "*", "#", "rem ", "REM ")):
            if CHINESE.search(line):
                return True
        elif line and not line.startswith("@echo off"):
            break
    return False


def main():
    """执行源码文档审查并输出覆盖统计，发现缺失时以非零状态退出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", help="可选 Git 基线提交，验证 Python AST 未发生行为变更")
    opts = parser.parse_args()
    errors = []
    python_files = nodes = headers = 0
    for path in tracked_files():
        suffix = path.suffix.lower()
        is_py = suffix in {".py", ".pyi"}
        supported = is_py or suffix in {".c", ".cpp", ".h", ".hpp", ".cmake", ".sh", ".bat", ".yml", ".yaml", ".toml"} or path.name in {"CMakeLists.txt", ".gitignore"}
        if not supported:
            continue
        source = (ROOT / path).read_text(encoding="utf-8-sig")
        if is_py:
            old = None
            if opts.baseline:
                result = subprocess.run(["git", "show", f"{opts.baseline}:{path.as_posix()}"], cwd=ROOT, capture_output=True)
                if result.returncode == 0:
                    old = result.stdout.decode("utf-8-sig")
            count, failures = check_python(path, source, old)
            python_files += 1
            nodes += count
            errors.extend(failures)
        else:
            headers += 1
            if not check_header(path, source):
                errors.append(f"{path}: 缺少中文文件头")
    print(f"DOC_AUDIT Python={python_files} nodes={nodes} other_headers={headers} errors={len(errors)}")
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
