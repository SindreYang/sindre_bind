"""认证加密的内存、文件互操作和失败保护测试。"""
import os
import struct
import pytest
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
        """模拟磁盘写入错误。
        
        Args:
            *args: 传入的调用参数。
        """
        raise OSError('disk full')
    monkeypatch.setattr(crypto.os, 'fsync', fail)
    with pytest.raises(OSError, match='disk full'): c.encrypt_file(src, dst)
    assert dst.read_bytes() == b'keep'
    assert len(list(tmp_path.iterdir())) == 2
