"""Authenticated AES-256-GCM encryption for bytes and streaming files.

The v1 format is shared by memory and file APIs. Legacy XOR ciphertext is rejected.
"""
import os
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


def _derive(password, salt):
    return Scrypt(salt=salt, length=32, n=2**14, r=8, p=1).derive(password)


def _parse_header(header):
    if len(header) != _HEADER_SIZE or not header.startswith(_MAGIC):
        raise ValueError('Invalid, truncated or unsupported encrypted data (legacy XOR is not supported)')
    return header[len(_MAGIC):len(_MAGIC)+16], header[-12:]


@contextmanager
def _atomic_output(path):
    """Commit only after every write and authentication check has succeeded."""
    dst = Path(path)
    if dst.exists() and not dst.is_file():
        raise ValueError("Output must be a regular file")
    fd, name = tempfile.mkstemp(prefix=f'.{dst.name}.', suffix='.tmp', dir=dst.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, dst)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _paths(src, dst):
    source, target = Path(src), Path(dst)
    if source.resolve() == target.resolve() or (target.exists() and os.path.samefile(source, target)):
        raise ValueError('Input and output must be different files')
    return source, target


class Crypto:
    """Encrypt using an explicit nonempty password (str or bytes).

    Each message gets a random salt and nonce. Wrong keys and tampering raise
    ValueError. File operations write atomically and never support in-place use.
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

    def encrypt_file(self, src_path, dst_path):
        src, dst = _paths(src_path, dst_path)
        header, key, nonce = self._new_header()
        encryptor = Cipher(algorithms.AES(key), modes.GCM(nonce)).encryptor()
        encryptor.authenticate_additional_data(header)
        with src.open('rb') as source, _atomic_output(dst) as target:
            target.write(header)
            while chunk := source.read(_BLOCK_SIZE):
                target.write(encryptor.update(chunk))
            target.write(encryptor.finalize())
            target.write(encryptor.tag)

    def decrypt_file(self, src_path, dst_path):
        src, dst = _paths(src_path, dst_path)
        with src.open('rb') as source:
            header = source.read(_HEADER_SIZE)
            salt, nonce = _parse_header(header)
            remaining = os.fstat(source.fileno()).st_size - _HEADER_SIZE - _TAG_SIZE
            if remaining < 0:
                raise ValueError('Truncated encrypted file')
            source.seek(-_TAG_SIZE, os.SEEK_END)
            tag = source.read(_TAG_SIZE)
            source.seek(_HEADER_SIZE)
            decryptor = Cipher(algorithms.AES(_derive(self._password, salt)), modes.GCM(nonce, tag)).decryptor()
            decryptor.authenticate_additional_data(header)
            try:
                with _atomic_output(dst) as target:
                    while remaining:
                        chunk = source.read(min(remaining, _BLOCK_SIZE))
                        if not chunk:
                            raise ValueError('Truncated encrypted file')
                        remaining -= len(chunk)
                        target.write(decryptor.update(chunk))
                    target.write(decryptor.finalize())
            except InvalidTag as e:
                raise ValueError('Wrong key or corrupted encrypted file') from e

    def is_encrypted_file(self, file_path):
        """Check format and minimum size; use decrypt_file to verify authenticity."""
        with Path(file_path).open('rb') as source:
            return os.fstat(source.fileno()).st_size >= _HEADER_SIZE + _TAG_SIZE and source.read(len(_MAGIC)) == _MAGIC

    def auto_process_file(self, src, dst):
        # A recognized prefix with an invalid length must be rejected, not encrypted again.
        with Path(src).open('rb') as source:
            prefix = source.read(len(_MAGIC))
        if prefix.startswith(b'SBCR') or prefix.startswith(b'CRYP'):
            self.decrypt_file(src, dst)
        else:
            self.encrypt_file(src, dst)


__all__ = ['Crypto']
