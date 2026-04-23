#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
import os
import sys
import tempfile

# 导入模块
sys.path.append(os.path.join(os.path.dirname(__file__),".."))
import sindre_bind


def get_test_file_path(filename: str = "bdl_Q3.h5") -> str:
    return os.path.join(os.path.dirname(__file__), "test_data", filename)

def test_memory_crypto():
    print("测试内存数据加解密功能...")
    crypt = sindre_bind.crypto.Crypto("my_secret_key_123")
    raw_data = b"Hello, PyTorch/ONNX test"
    try:
        encrypted_data = crypt.encrypt_memory(raw_data)
        decrypted_data = crypt.decrypt_memory(encrypted_data)
        if raw_data ==decrypted_data:
            print("✓ 内存加解密测试成功！")
            return True
        else:
            print("✗ 内存加解密测试失败：数据不匹配",decrypted_data)
            return False
    except Exception as e:
        print(f"✗ 内存加解密测试失败：{str(e)}")
        return False

def test_real_h5_file():
    print("\n【DEBUG】测试真实H5模型文件：test_data/bdl_Q3.h5...")
    raw_file = get_test_file_path("bdl_Q3.h5")

    # 第一步：检查原始文件是否存在
    if not os.path.exists(raw_file):
        print(f"✗ 测试文件不存在：{raw_file}")
        return False
    print(f"【DEBUG】原始文件存在：{raw_file}")
    print(f"【DEBUG】原始文件大小：{os.path.getsize(raw_file)} 字节")

    enc_file = raw_file + ".enc"
    dec_file = raw_file + ".dec"
    crypt = sindre_bind.crypto.Crypto("h5_file_test_key")

    try:
        # 第二步：加密文件
        print("【DEBUG】开始加密...")
        crypt.auto_process_file(raw_file, enc_file)
        print(f"【DEBUG】加密完成，加密文件存在：{os.path.exists(enc_file)}")
        if os.path.exists(enc_file):
            print(f"【DEBUG】加密文件大小：{os.path.getsize(enc_file)} 字节")

        # 第三步：校验加密文件
        check = crypt.is_encrypted_file(enc_file)
        print(f"【DEBUG】加密文件校验结果：{check}")
        assert check is True

        # 第四步：解密文件
        print("【DEBUG】开始解密...")
        crypt.auto_process_file(enc_file, dec_file)
        print(f"【DEBUG】解密完成，解密文件存在：{os.path.exists(dec_file)}")
        if os.path.exists(dec_file):
            print(f"【DEBUG】解密文件大小：{os.path.getsize(dec_file)} 字节")

        # 第五步：二进制对比
        with open(raw_file, "rb") as f1, open(dec_file, "rb") as f2:
            raw_bytes = f1.read()
            dec_bytes = f2.read()

        print(f"【DEBUG】原始数据长度：{len(raw_bytes)}")
        print(f"【DEBUG】解密数据长度：{len(dec_bytes)}")

        if raw_bytes == dec_bytes:
            print("✓ 真实H5文件加解密测试成功！")
            return True
        else:
            print("✗ 文件内容不匹配！")
            return False

    except Exception as e:
        print(f"✗ H5测试报错：{str(e)}")
        print("详细堆栈：", traceback.format_exc())
        return False
    finally:
        # 清理临时文件
        for f in [enc_file, dec_file]:
            if os.path.exists(f):
                os.remove(f)
                print(f"【DEBUG】已清理：{f}")

def test_auto_file_process():
    print("\n测试临时文件自动加解密功能...")
    crypt = sindre_bind.crypto.Crypto("test_file_key")
    test_content = b"test pt/onnx/h5"

    with tempfile.NamedTemporaryFile(delete=False, suffix='.bin') as f:
        f.write(test_content)
        raw_file = f.name

    encrypted_file = raw_file + ".enc"
    decrypted_file = raw_file + ".dec"

    try:
        crypt.auto_process_file(raw_file, encrypted_file)
        crypt.auto_process_file(encrypted_file, decrypted_file)
        with open(decrypted_file, 'rb') as f:
            if test_content == f.read():
                print("✓ 临时文件自动处理测试成功！")
                return True
        return False
    except:
        return False
    finally:
        for f in [raw_file, encrypted_file, decrypted_file]:
            if os.path.exists(f): os.remove(f)

def test_edge_cases():
    print("\n测试边界场景...")
    crypt = sindre_bind.crypto.Crypto("test_edge_key")
    wrong_crypt = sindre_bind.crypto.Crypto("wrong_key")
    success = True

    try:
        empty = b""
        enc = crypt.encrypt_memory(empty)
        dec = crypt.decrypt_memory(enc)
        print("✓ 空数据测试成功" if empty == dec else "✗ 空数据测试失败")
    except: success = False

    try:
        long_data = b"X" * 1024 * 1024
        enc = crypt.encrypt_memory(long_data)
        dec = crypt.decrypt_memory(enc)
        print("✓ 长数据测试成功" if long_data == dec else "✗ 长数据测试失败")
    except: success = False

    try:
        data = b"test_key"
        enc = crypt.encrypt_memory(data)
        dec_wrong = wrong_crypt.decrypt_memory(enc)
        print("✓ 错误密钥测试成功" if dec_wrong != data else "✗ 错误密钥测试失败")
    except: success = False

    return success

def test_file_check():
    print("\n测试加密文件校验功能...")
    crypt = sindre_bind.crypto.Crypto("check_key")
    with tempfile.NamedTemporaryFile(delete=False) as f: normal_file = f.name
    enc_file = normal_file + ".enc"
    crypt.encrypt_file(normal_file, enc_file)

    try:
        assert crypt.is_encrypted_file(normal_file) is False
        assert crypt.is_encrypted_file(enc_file) is True
        print("✓ 加密文件校验测试成功！")
        return True
    except:
        return False
    finally:
        os.remove(normal_file)
        os.remove(enc_file)

def main():
    print("=" * 60)
    print("Crypto C++ 加密模块 完整测试")
    print("=" * 60)

    test_cases = [test_memory_crypto, test_auto_file_process, test_file_check, test_edge_cases, test_real_h5_file]
    passed = sum(1 for t in test_cases if t())
    failed = len(test_cases) - passed

    print(f"\n测试总结果：{passed} 项通过 | {failed} 项失败")
    return failed == 0

if __name__ == "__main__":
    sys.exit(0 if main() else 1)