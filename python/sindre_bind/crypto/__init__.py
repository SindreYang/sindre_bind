"""AES-256-GCM 认证加密模块，支持字节数据与流式文件处理。

内存与文件接口共用 v1 格式，不接受旧 XOR 密文。"""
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
    """通过 Scrypt 派生 AES-256 密钥。
    
    Args:
        password: 密码字节。
        salt: 随机盐。
    
    Returns:
        32 字节密钥。
    """
    return Scrypt(salt=salt, length=32, n=2**14, r=8, p=1).derive(password)


def _parse_header(header):
    """解析并验证加密格式头。
    
    Args:
        header: 完整格式头字节。
    
    Returns:
        盐和 nonce 组成的二元组。
    
    Raises:
        ValueError: 格式不支持、头部截断或无效时。
    """
    if len(header) != _HEADER_SIZE or not header.startswith(_MAGIC):
        raise ValueError('Invalid, truncated or unsupported encrypted data (legacy XOR is not supported)')
    return header[len(_MAGIC):len(_MAGIC)+16], header[-12:]


@contextmanager
def _atomic_output(path):
    """使用临时文件实现成功后的原子替换。
    
    Args:
        path: 目标路径。
    
    Yields:
        可写二进制文件流；退出时刷新并替换，失败删除临时文件。
    
    Raises:
        ValueError: 已存在目标不是普通文件时。
        OSError: 写入或替换失败时。
    """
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
    """检查源文件和目标文件不是同一路径或硬链接。
    
    Args:
        src: 源路径。
        dst: 目标路径。
    
    Returns:
        两个 Path 对象。
    
    Raises:
        ValueError: 源目标相同时。
    """
    source, target = Path(src), Path(dst)
    if source.resolve() == target.resolve() or (target.exists() and os.path.samefile(source, target)):
        raise ValueError('Input and output must be different files')
    return source, target


class Crypto:
    """基于显式密码的认证加密工具。
    
    Notes:
        每条消息生成随机盐和 nonce，文件接口禁止原地处理。
    """
    def __init__(self, key):
        """初始化密码。
        
        Args:
            key: 非空字符串或字节密码。
        
        Raises:
            ValueError: 密码为空或类型不支持时。
        """
        if isinstance(key, str):
            key = key.encode('utf-8')
        if not isinstance(key, bytes) or not key:
            raise ValueError('An explicit nonempty key is required')
        self._password = key

    def _new_header(self):
        """创建随机加密头和派生密钥。
        
        Returns:
            格式头、密钥、nonce 三元组。
        """
        salt, nonce = os.urandom(16), os.urandom(12)
        return _MAGIC + salt + nonce, _derive(self._password, salt), nonce

    def encrypt_memory(self, data):
        """对内存字节执行认证加密。
        
        Args:
            data: 明文字节。
        
        Returns:
            包含格式头和认证标签的密文字节。
        
        Raises:
            TypeError: 输入不是 bytes 时。
        """
        if not isinstance(data, bytes):
            raise TypeError('data must be bytes')
        header, key, nonce = self._new_header()
        return header + AESGCM(key).encrypt(nonce, data, header)

    def decrypt_memory(self, data):
        """验证认证标签并解密内存数据。
        
        Args:
            data: 密文字节。
        
        Returns:
            明文字节。
        
        Raises:
            TypeError: 输入不是 bytes 时。
            ValueError: 数据截断、格式错误、密码错误或篡改时。
        """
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
        """分块加密文件并原子写入目标。
        
        Args:
            src_path: 明文文件路径。
            dst_path: 密文输出路径。
        
        Raises:
            ValueError: 输入输出为同一文件或目标无效时。
            OSError: 文件操作失败时。
        """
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
        """分块解密文件，认证成功后替换目标。
        
        Args:
            src_path: 密文文件路径。
            dst_path: 明文输出路径。
        
        Raises:
            ValueError: 密文截断、密码错误、认证失败或路径冲突时。
            OSError: 文件操作失败时。
        """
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
        """检查文件格式标识及最小长度。
        
        Args:
            file_path: 待检查文件路径。
        
        Returns:
            符合格式头和最小长度时为 True。
        
        Raises:
            OSError: 文件读取失败时。
        
        Notes:
            仅检查格式，不验证真实性。
        """
        with Path(file_path).open('rb') as source:
            return os.fstat(source.fileno()).st_size >= _HEADER_SIZE + _TAG_SIZE and source.read(len(_MAGIC)) == _MAGIC

    def auto_process_file(self, src, dst):
        """根据文件前缀自动选择加密或解密。
        
        Args:
            src: 源文件路径。
            dst: 目标文件路径。
        
        Raises:
            ValueError: 识别为密文但格式或认证失败，或路径冲突时。
            OSError: 文件操作失败时。
        """
        # A recognized prefix with an invalid length must be rejected, not encrypted again.
        with Path(src).open('rb') as source:
            prefix = source.read(len(_MAGIC))
        if prefix.startswith(b'SBCR') or prefix.startswith(b'CRYP'):
            self.decrypt_file(src, dst)
        else:
            self.encrypt_file(src, dst)


__all__ = ['Crypto']
