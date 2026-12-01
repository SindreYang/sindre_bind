import os
import struct
import pytest
from sindre_bind import crypto


@pytest.mark.parametrize('data', [b'', b'hello\x00\xff', b'X' * (1024*1024+17)])
def test_memory_roundtrip(data):
    c = crypto.Crypto('测试密钥')
    a, b = c.encrypt_memory(data), c.encrypt_memory(data)
    assert a != b
    assert c.decrypt_memory(a) == data


@pytest.mark.parametrize('key', ['', b'', None, 123])
def test_explicit_key(key):
    with pytest.raises(ValueError):
        crypto.Crypto(key)


@pytest.mark.parametrize('data', [b'', b'hello', os.urandom(1024*1024+17)])
def test_file_memory_interop(tmp_path, data):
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
    c = crypto.Crypto('key'); src = tmp_path / 'bad'; src.write_bytes(data)
    with pytest.raises(ValueError): c.decrypt_memory(data)
    with pytest.raises(ValueError): c.decrypt_file(src, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('operation', ['encrypt_file', 'decrypt_file', 'auto_process_file'])
def test_inplace_is_rejected(tmp_path, operation):
    c = crypto.Crypto('key'); src = tmp_path / 'file'; data = c.encrypt_memory(b'keep')
    src.write_bytes(data)
    with pytest.raises(ValueError): getattr(c, operation)(src, src)
    assert src.read_bytes() == data


def test_hardlink_rejected(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'; a.write_bytes(b'keep')
    os.link(a, b)
    with pytest.raises(ValueError): crypto.Crypto('key').encrypt_file(a,b)
    assert a.read_bytes() == b'keep'


def test_write_failure_is_reported(tmp_path, monkeypatch):
    c = crypto.Crypto('key'); src, dst = tmp_path / 'src', tmp_path / 'dst'
    src.write_bytes(b'hello'); dst.write_bytes(b'keep')
    def fail(*args): raise OSError('disk full')
    monkeypatch.setattr(crypto.os, 'fsync', fail)
    with pytest.raises(OSError, match='disk full'): c.encrypt_file(src, dst)
    assert dst.read_bytes() == b'keep'
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize('operation', ['encrypt_file', 'decrypt_file', 'auto_process_file', 'is_encrypted_file'])
def test_directory_input_rejected(tmp_path, operation):
    c = crypto.Crypto('key')
    args = (tmp_path,) if operation == 'is_encrypted_file' else (tmp_path, tmp_path / 'out')
    with pytest.raises(ValueError, match='regular file'):
        getattr(c, operation)(*args)


@pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='POSIX FIFO')
@pytest.mark.parametrize('operation', ['encrypt_file', 'decrypt_file', 'auto_process_file', 'is_encrypted_file'])
def test_fifo_rejected_without_blocking(tmp_path, operation):
    fifo = tmp_path / 'fifo'
    os.mkfifo(fifo)
    c = crypto.Crypto('key')
    args = (fifo,) if operation == 'is_encrypted_file' else (fifo, tmp_path / 'out')
    with pytest.raises(ValueError, match='regular file'):
        getattr(c, operation)(*args)


def test_symlink_policy(tmp_path):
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
    c = crypto.Crypto('key')
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    src.write_bytes(c.encrypt_memory(b'secret') if operation == 'decrypt_file' else b'plain')
    dst.write_bytes(b'keep')
    original = crypto.os.fsync
    def mutate(fd):
        original(fd)
        with src.open('ab') as stream:
            stream.write(b'changed')
    monkeypatch.setattr(crypto.os, 'fsync', mutate)
    with pytest.raises(OSError, match='Input file changed'):
        getattr(c, operation)(src, dst)
    assert dst.read_bytes() == b'keep'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['dst', 'src']


def test_auto_process_opens_source_once(tmp_path, monkeypatch):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    c = crypto.Crypto('key')
    src.write_bytes(c.encrypt_memory(b'plain'))
    original = crypto.os.open
    count = 0
    def tracked(path, *args, **kwargs):
        nonlocal count
        if os.fspath(path) == os.fspath(src):
            count += 1
        return original(path, *args, **kwargs)
    monkeypatch.setattr(crypto.os, 'open', tracked)
    c.auto_process_file(src, dst)
    assert count == 1
    assert dst.read_bytes() == b'plain'


def test_long_filename(tmp_path):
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
    c = crypto.Crypto('key')
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    src.write_bytes(b'plain')
    dst.write_bytes(b'keep')
    def fail(*args):
        raise OSError('replace failed')
    monkeypatch.setattr(crypto.os, 'replace', fail)
    with pytest.raises(OSError, match='replace failed'):
        c.encrypt_file(src, dst)
    assert dst.read_bytes() == b'keep'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['dst', 'src']


def test_streaming_large_file_and_parallel_independent_outputs(tmp_path):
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
