"""认证加密的内存、文件互操作和失败保护测试。"""
import os
import struct
import pytest
from types import SimpleNamespace
from sindre_bind import crypto


@pytest.mark.parametrize('data', [b'', b'hello\x00\xff', b'X' * (1024*1024+17)])
def test_memory_roundtrip(data):
    """验证随机密文及解密往返。
    
    Args:
        data: 待测字节数据。
    """
    c = crypto.Crypto('测试密钥')
    a, b = c.encrypt_memory(data), c.encrypt_memory(data)
    assert a != b
    assert c.decrypt_memory(a) == data


@pytest.mark.parametrize('key', ['', b'', None, 123])
def test_explicit_key(key):
    """验证无效密码被拒绝。
    
    Args:
        key: 待测密码。
    """
    with pytest.raises(ValueError):
        crypto.Crypto(key)


@pytest.mark.parametrize('data', [b'', b'hello', os.urandom(1024*1024+17)])
def test_file_memory_interop(tmp_path, data):
    """验证内存与文件密文格式互操作。
    
    Args:
        tmp_path: 临时目录。
        data: 待测字节数据。
    """
    c = crypto.Crypto('password')
    src, enc, dec = [tmp_path / x for x in ('源文件', '密文', '输出')]
    src.write_bytes(data)
    c.encrypt_file(src, enc)
    assert c.is_encrypted_file(enc)
    assert c.decrypt_memory(enc.read_bytes()) == data
    c.decrypt_file(enc, dec)
    assert dec.read_bytes() == data
    enc.write_bytes(c.encrypt_memory(data))
    c.auto_process_file(enc, dec)
    assert dec.read_bytes() == data
    c.auto_process_file(src, enc)
    assert c.decrypt_memory(enc.read_bytes()) == data


@pytest.mark.parametrize('mutation', ['wrong_key', 'header', 'body', 'tag', 'truncate'])
def test_authentication_preserves_destination(tmp_path, mutation):
    """验证认证失败保留原目标。
    
    Args:
        tmp_path: 临时目录。
        mutation: 密文或密码修改方式。
    """
    c = crypto.Crypto('key')
    data = bytearray(c.encrypt_memory(b'sensitive data'))
    if mutation == 'wrong_key':
        c = crypto.Crypto('wrong')
    elif mutation == 'truncate':
        data = data[:-1]
    else:
        position = {'header': 8, 'body': 35, 'tag': -1}[mutation]
        data[position] ^= 1
    src, dst = tmp_path / 'bad', tmp_path / 'destination'
    src.write_bytes(data); dst.write_bytes(b'keep me')
    with pytest.raises(ValueError):
        c.decrypt_memory(bytes(data))
    with pytest.raises(ValueError):
        c.decrypt_file(src, dst)
    assert dst.read_bytes() == b'keep me'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['bad', 'destination']


@pytest.mark.parametrize('data', [b'', b'SBCR', b'SBCR\x01', struct.pack('<II', 0x50595243, 0)+b'a', struct.pack('<II', 0x50595243, 2**32-1)])
def test_malformed(tmp_path, data):
    """验证无效密文被拒绝。
    
    Args:
        tmp_path: 临时目录。
        data: 待测字节数据。
    """
    c = crypto.Crypto('key'); src = tmp_path / 'bad'; src.write_bytes(data)
    with pytest.raises(ValueError): c.decrypt_memory(data)
    with pytest.raises(ValueError): c.decrypt_file(src, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('operation', ['encrypt_file', 'decrypt_file', 'auto_process_file'])
def test_inplace_is_rejected(tmp_path, operation):
    """验证禁止原地操作。
    
    Args:
        tmp_path: 临时目录。
        operation: 待测操作名称。
    """
    c = crypto.Crypto('key'); src = tmp_path / 'file'; data = c.encrypt_memory(b'keep')
    src.write_bytes(data)
    with pytest.raises(ValueError): getattr(c, operation)(src, src)
    assert src.read_bytes() == data


def test_hardlink_rejected(tmp_path):
    """验证拒绝源目标硬链接冲突。
    
    Args:
        tmp_path: 临时目录。
    """
    a, b = tmp_path / 'a', tmp_path / 'b'; a.write_bytes(b'keep')
    os.link(a, b)
    with pytest.raises(ValueError): crypto.Crypto('key').encrypt_file(a,b)
    assert a.read_bytes() == b'keep'


def test_write_failure_is_reported(tmp_path, monkeypatch):
    """验证写入失败保留原文件并清理临时文件。
    
    Args:
        tmp_path: 临时目录。
        monkeypatch: pytest 替换工具。
    """
    c = crypto.Crypto('key'); src, dst = tmp_path / 'src', tmp_path / 'dst'
    src.write_bytes(b'hello'); dst.write_bytes(b'keep')
    def fail(*args):
        """模拟磁盘写入失败。

        Args:
            *args: 传入的调用参数。
        """
        raise OSError('disk full')
    monkeypatch.setattr(crypto.os, 'fsync', fail)
    with pytest.raises(OSError, match='disk full'): c.encrypt_file(src, dst)
    assert dst.read_bytes() == b'keep'
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize('operation', ['encrypt_file', 'decrypt_file', 'auto_process_file', 'is_encrypted_file'])
def test_directory_input_rejected(tmp_path, operation):
    """验证所有文件入口拒绝目录。

    Args:
        tmp_path: pytest 临时目录。
        operation: 待测文件操作名称。
    """
    c = crypto.Crypto('key')
    args = (tmp_path,) if operation == 'is_encrypted_file' else (tmp_path, tmp_path / 'out')
    with pytest.raises(ValueError, match='regular file'):
        getattr(c, operation)(*args)


@pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='POSIX FIFO')
@pytest.mark.parametrize('operation', ['encrypt_file', 'decrypt_file', 'auto_process_file', 'is_encrypted_file'])
def test_fifo_rejected_without_blocking(tmp_path, operation):
    """验证 FIFO 输入被立即拒绝，不会阻塞等待写入端。

    Args:
        tmp_path: pytest 临时目录。
        operation: 待测文件操作名称。
    """
    fifo = tmp_path / 'fifo'
    os.mkfifo(fifo)
    c = crypto.Crypto('key')
    args = (fifo,) if operation == 'is_encrypted_file' else (fifo, tmp_path / 'out')
    with pytest.raises(ValueError, match='regular file'):
        getattr(c, operation)(*args)


def test_symlink_policy(tmp_path):
    """验证输入符号链接允许读取，输出符号链接拒绝替换。

    Args:
        tmp_path: pytest 临时目录。
    """
    src, alias, dst, target = [tmp_path / x for x in ('src', 'alias', 'dst', 'target')]
    src.write_bytes(b'keep')
    target.write_bytes(b'original')
    try:
        alias.symlink_to(src)
        dst.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip('Symbolic links unavailable')
    c = crypto.Crypto('key')
    c.encrypt_file(alias, tmp_path / 'enc')
    assert c.decrypt_memory((tmp_path / 'enc').read_bytes()) == b'keep'
    with pytest.raises(ValueError, match='symbolic link'):
        c.encrypt_file(src, dst)
    assert dst.is_symlink() and target.read_bytes() == b'original'


@pytest.mark.parametrize('operation', ['encrypt_file', 'decrypt_file', 'auto_process_file'])
def test_source_mutation_preserves_destination(tmp_path, monkeypatch, operation):
    """验证源文件处理期间增长时拒绝提交并保留旧目标。

    Args:
        tmp_path: pytest 临时目录。
        monkeypatch: pytest 替换工具。
        operation: 待测文件操作名称。
    """
    c = crypto.Crypto('key')
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    src.write_bytes(c.encrypt_memory(b'secret') if operation == 'decrypt_file' else b'plain')
    dst.write_bytes(b'keep')
    original = crypto.os.fsync
    def mutate(fd):
        """在同步输出时追加源文件内容。

        Args:
            fd: 临时输出文件描述符。
        """
        original(fd)
        with src.open('ab') as stream:
            stream.write(b'changed')
    monkeypatch.setattr(crypto.os, 'fsync', mutate)
    with pytest.raises(OSError, match='Input file changed'):
        getattr(c, operation)(src, dst)
    assert dst.read_bytes() == b'keep'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['dst', 'src']


def test_auto_process_opens_source_once(tmp_path, monkeypatch):
    """验证自动识别和处理复用同一个源文件描述符。

    Args:
        tmp_path: pytest 临时目录。
        monkeypatch: pytest 替换工具。
    """
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    c = crypto.Crypto('key')
    src.write_bytes(c.encrypt_memory(b'plain'))
    original = crypto.os.open
    count = 0
    def tracked(path, *args, **kwargs):
        """记录指定源路径的打开次数。

        Args:
            path: 待打开路径。
            *args: 传递给 os.open 的位置参数。
            **kwargs: 传递给 os.open 的关键字参数。
        """
        nonlocal count
        if os.fspath(path) == os.fspath(src):
            count += 1
        return original(path, *args, **kwargs)
    monkeypatch.setattr(crypto.os, 'open', tracked)
    c.auto_process_file(src, dst)
    assert count == 1
    assert dst.read_bytes() == b'plain'


def test_long_filename(tmp_path):
    """验证长目标文件名不会导致临时文件名超过文件系统限制。

    Args:
        tmp_path: pytest 临时目录。
    """
    src = tmp_path / 'src'
    src.write_bytes(b'plain')
    dst = tmp_path / ('x' * 240)
    try:
        dst.touch()
    except OSError:
        pytest.skip('Filesystem path length limit')
    c = crypto.Crypto('key')
    c.encrypt_file(src, dst)
    assert c.decrypt_memory(dst.read_bytes()) == b'plain'


def test_file_limit(tmp_path, monkeypatch):
    """验证加密和解密均执行 AES-GCM 文件长度限制。

    Args:
        tmp_path: pytest 临时目录。
        monkeypatch: pytest 替换工具。
    """
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    c = crypto.Crypto('key')
    src.write_bytes(b'12345')
    enc = c.encrypt_memory(b'12345')
    monkeypatch.setattr(crypto, '_MAX_FILE_BYTES', 4)
    with pytest.raises(ValueError, match='size limit'):
        c.encrypt_file(src, dst)
    src.write_bytes(enc)
    with pytest.raises(ValueError, match='size limit'):
        c.decrypt_file(src, dst)
    assert not dst.exists()


def test_replace_failure_preserves_destination(tmp_path, monkeypatch):
    """验证原子替换失败时保留旧目标并清理临时文件。

    Args:
        tmp_path: pytest 临时目录。
        monkeypatch: pytest 替换工具。
    """
    c = crypto.Crypto('key')
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    src.write_bytes(b'plain')
    dst.write_bytes(b'keep')
    def fail(*args):
        """模拟目标替换失败。

        Args:
            *args: 传入的调用参数。
        """
        raise OSError('replace failed')
    monkeypatch.setattr(crypto.os, 'replace', fail)
    with pytest.raises(OSError, match='replace failed'):
        c.encrypt_file(src, dst)
    assert dst.read_bytes() == b'keep'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['dst', 'src']


def test_streaming_large_file_and_parallel_independent_outputs(tmp_path):
    """验证大文件分块往返和多个独立目标的并行处理。

    Args:
        tmp_path: pytest 临时目录。
    """
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha256
    src = tmp_path / 'src'
    block = os.urandom(1024 * 1024)
    expected = sha256()
    with src.open('wb') as f:
        for _ in range(16):
            f.write(block)
            expected.update(block)
    c = crypto.Crypto('key')
    def roundtrip(i):
        """并行加密、解密并校验文件摘要。

        Args:
            i: 并行任务编号。
        """
        enc, dec = tmp_path / f'enc{i}', tmp_path / f'dec{i}'
        c.encrypt_file(src, enc)
        c.decrypt_file(enc, dec)
        with dec.open('rb') as stream:
            result = sha256()
            while chunk := stream.read(1024 * 1024):
                result.update(chunk)
        assert result.digest() == expected.digest()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(roundtrip, range(4)))
    assert not list(tmp_path.glob('.sbcr-*.tmp'))


def test_source_path_timestamp_precision_does_not_reject_same_file(tmp_path, monkeypatch):
    """验证路径时间戳精度差异不会误判同一源文件。

    Args:
        tmp_path: 临时目录。
        monkeypatch: pytest 替换工具。
    """
    src = tmp_path / 'src'
    src.write_bytes(b'unchanged')
    original_stat = crypto.Path.stat
    with crypto._open_source(src) as (source, info):
        def rounded_stat(path, *args, **kwargs):
            """模拟路径查询时间戳的精度舍入。

            Args:
                path: 查询路径。
                *args: 位置参数。
                **kwargs: 关键字参数。
            """
            current = original_stat(path, *args, **kwargs)
            if path == src:
                return SimpleNamespace(st_dev=current.st_dev, st_ino=current.st_ino,
                                       st_mode=current.st_mode, st_size=current.st_size,
                                       st_mtime_ns=current.st_mtime_ns + 1,
                                       st_ctime_ns=current.st_ctime_ns + 1)
            return current
        monkeypatch.setattr(crypto.Path, 'stat', rounded_stat)
        crypto._check_source(source, src, info)


@pytest.mark.skipif(os.name == 'nt', reason='Windows open-handle rename semantics differ')
def test_source_path_replacement_preserves_destination(tmp_path, monkeypatch):
    """验证处理期间源路径被替换时不提交结果。

    Args:
        tmp_path: 临时目录。
        monkeypatch: pytest 替换工具。
    """
    c = crypto.Crypto('key')
    src, moved, dst = tmp_path / 'src', tmp_path / 'original', tmp_path / 'dst'
    src.write_bytes(b'original')
    dst.write_bytes(b'keep')
    original_fsync = crypto.os.fsync
    def replace_source(fd):
        """同步临时输出后替换源路径。

        Args:
            fd: 临时输出文件描述符。
        """
        original_fsync(fd)
        src.rename(moved)
        src.write_bytes(b'replacement')
    monkeypatch.setattr(crypto.os, 'fsync', replace_source)
    with pytest.raises(OSError, match='Input file changed'):
        c.encrypt_file(src, dst)
    assert dst.read_bytes() == b'keep'
    assert moved.read_bytes() == b'original'
    assert src.read_bytes() == b'replacement'
    assert not list(tmp_path.glob('.sbcr-*.tmp'))
