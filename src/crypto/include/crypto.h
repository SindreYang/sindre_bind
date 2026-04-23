#ifndef CRYPTO_H
#define CRYPTO_H

#include <vector>
#include <string>
#include <cstdint>
class Crypto {
private:
    std::string master_key;
    static constexpr size_t BLOCK_SIZE = 4096;
    static constexpr uint32_t MAGIC_NUMBER = 0x50595243;
    static constexpr size_t SESSION_KEY_LEN = 16;

    void xor_process(const char* input, char* output, size_t len, const std::string& key);
    std::string generate_session_key();
    std::string encrypt_session_key(const std::string& sk);
    std::string decrypt_session_key(const std::string& ek);

public:
    explicit Crypto(const std::string& key = "");
    ~Crypto() = default;

    // 内存加解密（直接使用主密钥，修复核心bug）
    std::string encrypt_memory(const std::string& data);
    std::string decrypt_memory(const std::string& data);

    // 文件操作
    void encrypt_file(const std::string& src_path, const std::string& dst_path);
    void decrypt_file(const std::string& src_path, const std::string& dst_path);
    bool is_encrypted_file(const std::string& file_path);
    void auto_process_file(const std::string& src, const std::string& dst);
};

#endif