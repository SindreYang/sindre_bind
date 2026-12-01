"""Authenticated AES-256-GCM encryption for bytes and streaming files.

The v1 format is shared by memory and file APIs. Legacy XOR ciphertext is rejected.
"""
import os
import stat
import tempfile
from pathlib import Path
from contextlib import contextmanager

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

_MAGIC = b'SBCR\x01'
_HEADER_SIZE = len(_MAGIC) + 16 + 12
_TAG_SIZE = 16
_BLOCK_SIZE = 1024 * 1024
# AES-GCM permits at most 2**39 - 256 plaintext bits per nonce.
_MAX_FILE_BYTES = (1 << 36) - 32


def _derive(password, salt):
    return Scrypt(salt=salt, length=32, n=2**14, r=8, p=1).derive(password)


def _parse_header(header):
    if len(header) != _HEADER_SIZE or not header.startswith(_MAGIC):
        raise ValueError('Invalid, truncated or unsupported encrypted data (legacy XOR is not supported)')
    return header[len(_MAGIC):len(_MAGIC)+16], header[-12:]


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _open_source(path):
    """Open once and reject special files, including FIFOs on POSIX."""
    path = Path(path)
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('Input must be a regular file')
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('Input must be a regular file')
        stream = os.fdopen(fd, 'rb')
        fd = None
        with stream:
            yield stream, info
    finally:
        if fd is not None:
            os.close(fd)


def _check_source(source, path, info):
    expected = _signature(info)
    if _signature(os.fstat(source.fileno())) != expected:
        raise OSError('Input file changed during processing')
    try:
        current = path.stat()
    except FileNotFoundError as exc:
        raise OSError('Input file changed during processing') from exc
    if _signature(current) != expected:
        raise OSError('Input file changed during processing')


def _check_target(dst, info):
    try:
        target = dst.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(target.st_mode):
        raise ValueError('Output must be a regular file, not a symbolic link')
    if os.path.samestat(info, target):
        raise ValueError('Input and output must be different files')


@contextmanager
def _atomic_output(dst, source, src, info):
    """Commit only after all writes, authentication and source checks."""
    _check_target(dst, info)
    # Use a short independent name, even when dst is near NAME_MAX.
    fd, name = tempfile.mkstemp(prefix='.sbcr-', suffix='.tmp', dir=dst.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            fd = None
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        _check_source(source, src, info)
        _check_target(dst, info)
        os.replace(name, dst)
    finally:
        if fd is not None:
            os.close(fd)
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass


def _read_exact_chunks(source, remaining):
    while remaining:
        chunk = source.read(min(remaining, _BLOCK_SIZE))
        if not chunk:
            raise ValueError('Truncated input file')
        remaining -= len(chunk)
        yield chunk


def _check_size(size):
    if not 0 <= size <= _MAX_FILE_BYTES:
        raise ValueError('File exceeds AES-GCM v1 size limit (64 GiB minus 32 bytes)')


class Crypto:
    """Encrypt using an explicit nonempty password (str or bytes).

    Each message gets a random salt and nonce. Wrong keys and tampering raise
    ValueError. File operations write atomically and never support in-place use.
    Input symbolic links to regular files are accepted; output symbolic links
    are rejected. Concurrent writers to one destination are not coordinated.
    A forced process termination may leave a private temporary file containing
    plaintext during decryption. Use a trusted destination directory.
    """
    def __init__(self, key):
        if isinstance(key, str):
            key = key.encode('utf-8')
        if not isinstance(key, bytes) or not key:
            raise ValueError('An explicit nonempty key is required')
        self._password = key

    def _new_header(self):
        salt, nonce = os.urandom(16), os.urandom(12)
        return _MAGIC + salt + nonce, _derive(self._password, salt), nonce

    def encrypt_memory(self, data):
        if not isinstance(data, bytes):
            raise TypeError('data must be bytes')
        header, key, nonce = self._new_header()
        return header + AESGCM(key).encrypt(nonce, data, header)

    def decrypt_memory(self, data):
        if not isinstance(data, bytes):
            raise TypeError('data must be bytes')
        if len(data) < _HEADER_SIZE + _TAG_SIZE:
            raise ValueError('Truncated encrypted data')
        header = data[:_HEADER_SIZE]
        salt, nonce = _parse_header(header)
        try:
            return AESGCM(_derive(self._password, salt)).decrypt(nonce, data[_HEADER_SIZE:], header)
        except InvalidTag as e:
            raise ValueError('Wrong key or corrupted encrypted data') from e

    def _encrypt_stream(self, source, src, dst, info):
        _check_size(info.st_size)
        header, key, nonce = self._new_header()
        encryptor = Cipher(algorithms.AES(key), modes.GCM(nonce)).encryptor()
        encryptor.authenticate_additional_data(header)
        with _atomic_output(dst, source, src, info) as target:
            target.write(header)
            for chunk in _read_exact_chunks(source, info.st_size):
                target.write(encryptor.update(chunk))
            if source.read(1):
                raise OSError('Input file changed during processing')
            target.write(encryptor.finalize())
            target.write(encryptor.tag)

    def _decrypt_stream(self, source, src, dst, info):
        header = source.read(_HEADER_SIZE)
        salt, nonce = _parse_header(header)
        remaining = info.st_size - _HEADER_SIZE - _TAG_SIZE
        if remaining < 0:
            raise ValueError('Truncated encrypted file')
        _check_size(remaining)
        source.seek(_HEADER_SIZE + remaining)
        tag = source.read(_TAG_SIZE)
        if len(tag) != _TAG_SIZE:
            raise ValueError('Truncated encrypted file')
        if source.read(1):
            raise OSError('Input file changed during processing')
        source.seek(_HEADER_SIZE)
        decryptor = Cipher(algorithms.AES(_derive(self._password, salt)), modes.GCM(nonce, tag)).decryptor()
        decryptor.authenticate_additional_data(header)
        try:
            with _atomic_output(dst, source, src, info) as target:
                for chunk in _read_exact_chunks(source, remaining):
                    target.write(decryptor.update(chunk))
                # Read back the tag and verify that the file did not grow.
                if source.read(_TAG_SIZE) != tag or source.read(1):
                    raise OSError('Input file changed during processing')
                target.write(decryptor.finalize())
        except InvalidTag as e:
            raise ValueError('Wrong key or corrupted encrypted file') from e

    def encrypt_file(self, src_path, dst_path):
        src, dst = Path(src_path), Path(dst_path)
        with _open_source(src) as (source, info):
            _check_target(dst, info)
            self._encrypt_stream(source, src, dst, info)

    def decrypt_file(self, src_path, dst_path):
        src, dst = Path(src_path), Path(dst_path)
        with _open_source(src) as (source, info):
            _check_target(dst, info)
            self._decrypt_stream(source, src, dst, info)

    def is_encrypted_file(self, file_path):
        """Check format and minimum size; use decrypt_file to verify authenticity."""
        with _open_source(file_path) as (source, info):
            return info.st_size >= _HEADER_SIZE + _TAG_SIZE and source.read(len(_MAGIC)) == _MAGIC

    def auto_process_file(self, src, dst):
        src, dst = Path(src), Path(dst)
        with _open_source(src) as (source, info):
            _check_target(dst, info)
            prefix = source.read(len(_MAGIC))
            source.seek(0)
            # Use the same open descriptor for detection and processing.
            if prefix.startswith(b'SBCR') or prefix.startswith(b'CRYP'):
                self._decrypt_stream(source, src, dst, info)
            else:
                self._encrypt_stream(source, src, dst, info)


__all__ = ['Crypto']
