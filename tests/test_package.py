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
        "import sys; import sindre_bind; assert 'sindre_bind.gco' not in sys.modules; "
        "from sindre_bind import crypto; assert 'sindre_bind.gco' not in sys.modules; "
        "assert 'sindre_bind.meshfix' not in sys.modules; "
        "assert crypto.Crypto('key').decrypt_memory(crypto.Crypto('key').encrypt_memory(b'hello')) == b'hello'"],check=True)
