import subprocess
import sys
from importlib.metadata import version
import sindre_bind


def test_version_matches_distribution():
    assert sindre_bind.__version__ == version('sindre_bind')


def test_imports_are_lazy_and_independent():
    subprocess.run([sys.executable,'-c',
        "import sys; import sindre_bind; assert 'sindre_bind.gco' not in sys.modules; "
        "from sindre_bind import crypto; assert 'sindre_bind.gco' not in sys.modules; "
        "assert 'sindre_bind.meshfix' not in sys.modules; "
        "assert crypto.Crypto('key').decrypt_memory(crypto.Crypto('key').encrypt_memory(b'hello')) == b'hello'"],check=True)
