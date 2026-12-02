"""AES-256-GCM 认证加密模块，支持字节数据与流式文件处理。

内存与文件接口共用 v1 格式，不接受旧 XOR 密文。"""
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


def _signature(info):
    """提取文件身份及内容变更元数据。

    Args:
        info: 文件 stat 信息。

    Returns:
        设备号、文件索引、大小、修改时间和状态变更时间。
    """
    return (info.st_dev, info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _open_source(path):
    """打开源文件一次，并拒绝目录、FIFO 等特殊文件。

    Args:
        path: 源文件路径。

    Returns:
        上下文管理器产出打开的二进制流及初始文件信息。

    Raises:
        ValueError: 输入不是普通文件时。
        OSError: 打开文件失败时。
    """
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
    """确认打开的文件内容未变化，且路径仍指向同一文件。

    Args:
        source: 已打开的源文件流。
        path: 源文件路径。
        info: 打开时记录的文件信息。

    Raises:
        OSError: 文件内容变化、路径被替换或源文件消失时。

    Notes:
        句柄元数据用于检测内容变化；路径 stat 只比较设备号和文件索引，避免 Windows 时间戳精度差异造成误报。
    """
    expected = _signature(info)
    if _signature(os.fstat(source.fileno())) != expected:
        raise OSError('Input file changed during processing')
    try:
        current = path.stat()
    except FileNotFoundError as exc:
        raise OSError('Input file changed during processing') from exc
    if not stat.S_ISREG(current.st_mode) or not os.path.samestat(info, current):
        raise OSError('Input file changed during processing')


def _check_target(dst, info):
    """拒绝输出符号链接及与源文件相同的目标。

    Args:
        dst: 输出路径。
        info: 源文件信息。

    Raises:
        ValueError: 目标不是普通文件或与源文件为同一文件时。
    """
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
    """将完整输出写入同目录短名称临时文件，成功后原子替换。

    Args:
        dst: 输出目标路径。
        source: 已打开的源文件流。
        src: 源文件路径。
        info: 源文件初始信息。

    Returns:
        可写二进制临时文件流。

    Raises:
        OSError: 写入、同步、源文件校验或替换失败时。

    Notes:
        异常时清理临时文件并保留已有目标。
    """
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
    """按固定块大小读取指定字节数。

    Args:
        source: 输入文件流。
        remaining: 尚需读取的字节数。

    Returns:
        逐块产生二进制数据。

    Raises:
        ValueError: 文件提前结束时。
    """
    while remaining:
        chunk = source.read(min(remaining, _BLOCK_SIZE))
        if not chunk:
            raise ValueError('Truncated input file')
        remaining -= len(chunk)
        yield chunk


def _check_size(size):
    """检查单个文件是否超过 AES-GCM v1 的明文长度上限。

    Args:
        size: 明文字节数。

    Raises:
        ValueError: 长度为负数或超过 64 GiB 减 32 字节时。
    """
    if not 0 <= size <= _MAX_FILE_BYTES:
        raise ValueError('File exceeds AES-GCM v1 size limit (64 GiB minus 32 bytes)')


class Crypto:
    """基于显式密码的 AES-256-GCM 认证加密工具。

        Notes:
            每条消息使用随机盐和 nonce，内存与文件接口共用 v1 格式。
            文件操作分块执行，认证成功后原子替换目标，不支持原地处理。
            输入符号链接允许指向普通文件；输出符号链接及硬链接别名被拒绝。
            强制终止可能遗留包含明文的临时文件；目标目录必须可信。
            同一目标路径的并发写入不协调，最后成功替换者生效。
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

    def _encrypt_stream(self, source, src, dst, info):
        """使用 AES-256-GCM 对源文件分块加密并原子提交。

        Args:
            source: 已打开的源文件流。
            src: 源文件路径。
            dst: 输出路径。
            info: 源文件初始信息。

        Raises:
            ValueError: 文件长度超过 v1 限制时。
            OSError: 源文件变化或写入失败时。
        """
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
        """分块解密并在 GCM 认证成功后原子提交。

        Args:
            source: 已打开的密文文件流。
            src: 密文路径。
            dst: 明文输出路径。
            info: 密文文件初始信息。

        Raises:
            ValueError: 密文格式、长度、密码或认证标签无效时。
            OSError: 源文件变化或写入失败时。
        """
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
        """分块加密文件并原子写入目标。
        
        Args:
            src_path: 明文文件路径。
            dst_path: 密文输出路径。
        
        Raises:
            ValueError: 输入输出为同一文件或目标无效时。
            OSError: 文件操作失败时。
        """
        src, dst = Path(src_path), Path(dst_path)
        with _open_source(src) as (source, info):
            _check_target(dst, info)
            self._encrypt_stream(source, src, dst, info)

    def decrypt_file(self, src_path, dst_path):
        """分块解密文件，认证成功后替换目标。
        
        Args:
            src_path: 密文文件路径。
            dst_path: 明文输出路径。
        
        Raises:
            ValueError: 密文截断、密码错误、认证失败或路径冲突时。
            OSError: 文件操作失败时。
        """
        src, dst = Path(src_path), Path(dst_path)
        with _open_source(src) as (source, info):
            _check_target(dst, info)
            self._decrypt_stream(source, src, dst, info)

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
        with _open_source(file_path) as (source, info):
            return info.st_size >= _HEADER_SIZE + _TAG_SIZE and source.read(len(_MAGIC)) == _MAGIC

    def auto_process_file(self, src, dst):
        """根据文件前缀自动选择加密或解密。
        
        Args:
            src: 源文件路径。
            dst: 目标文件路径。
        
        Raises:
            ValueError: 识别为密文但格式或认证失败，或路径冲突时。
            OSError: 文件操作失败时。
        """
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
