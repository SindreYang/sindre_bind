"""安装包版本及独立惰性加载测试。"""
import subprocess
import sys
from importlib.metadata import version
import sindre_bind


def test_version_matches_distribution():
    """验证模块版本与安装包元数据一致。"""
    assert sindre_bind.__version__ == version('sindre_bind')


def test_imports_are_lazy_and_independent():
    """验证各子模块独立按需加载。"""
    subprocess.run([sys.executable,'-c',
        "import sys; import sindre_bind; assert 'sindre_bind.optimization.gco' not in sys.modules; "
        "from sindre_bind import crypto; assert 'sindre_bind.optimization.gco' not in sys.modules; "
        "assert 'sindre_bind.geometry.meshfix' not in sys.modules; "
        "assert crypto.Crypto('key').decrypt_memory(crypto.Crypto('key').encrypt_memory(b'hello')) == b'hello'"],check=True)


def test_public_namespaces():
    """验证顶层只导出功能分类，不保留旧算法入口。"""
    assert set(sindre_bind.__all__) == {'crypto', 'geometry', 'optimization'}
    subprocess.run([sys.executable, '-c', """
import importlib.util
from sindre_bind.geometry import voxelize
from sindre_bind.optimization import gco
assert importlib.util.find_spec('sindre_bind.voxelize') is None
assert importlib.util.find_spec('sindre_bind.gco') is None
"""], check=True)
