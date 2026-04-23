#include "crypto.h"
#include <stdexcept>
#include <fstream>
#include <random>
#include <filesystem>
#include <cstring>

namespace fs = std::filesystem;

// 构造函数（主密钥）
Crypto::Crypto(const std::string& key) {
    if (key.empty()) {
        this->master_key = "YANGxinqwertyuiopasdfghjklzxcvbnm1234567890520";
    } else {
        this->master_key = key;
    }
    if (master_key.empty()) throw std::invalid_argument("主密钥不能为空");
}

// 核心XOR算法
void Crypto::xor_process(const char* input, char* output, size_t len, const std::string& key) {
    size_t key_len = key.size();
    for (size_t i = 0; i < len; ++i) {
        output[i] = input[i] ^ key[i % key_len];
    }
}

// 生成随机会话密钥（每个文件唯一）
std::string Crypto::generate_session_key() {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(32, 126);
    std::string key;
    for (size_t i = 0; i < SESSION_KEY_LEN; ++i)
        key += static_cast<char>(dis(gen));
    return key;
}

// 会话密钥加解密（用主密钥保护）
std::string Crypto::encrypt_session_key(const std::string& sk) {
    std::string res; res.resize(sk.size());
    xor_process(sk.data(), res.data(), sk.size(), master_key);
    return res;
}

std::string Crypto::decrypt_session_key(const std::string& ek) {
    std::string res; res.resize(ek.size());
    xor_process(ek.data(), res.data(), ek.size(), master_key);
    return res;
}

std::string Crypto::encrypt_memory(const std::string& data) {
    std::string out(data.size(), 0);
    xor_process(data.data(), out.data(), data.size(), master_key);
    return out;
}

std::string Crypto::decrypt_memory(const std::string& data) {
    std::string out(data.size(), 0);
    xor_process(data.data(), out.data(), data.size(), master_key);
    return out;
}

// ==================== 文件加密（魔数 + 会话密钥 + 分块处理） ====================
void Crypto::encrypt_file(const std::string& src_path, const std::string& dst_path) {
    try {
        fs::path src = fs::u8path(src_path);
        fs::path dst = fs::u8path(dst_path);

        std::ifstream in(src, std::ios::binary);
        if (!in) throw std::runtime_error("源文件打开失败");
        std::ofstream out(dst, std::ios::binary);
        if (!out) throw std::runtime_error("目标文件打开失败");

        // 写入魔数
        uint32_t magic = MAGIC_NUMBER;
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));

        // 写入加密后的会话密钥
        auto session_key = generate_session_key();
        auto enc_sk = encrypt_session_key(session_key);
        uint32_t sk_len = enc_sk.size();
        out.write(reinterpret_cast<const char*>(&sk_len), sizeof(sk_len));
        out.write(enc_sk.data(), sk_len);

        // 分块加密
        char buffer[BLOCK_SIZE];
        while (true) {
            in.read(buffer, BLOCK_SIZE);
            size_t read = in.gcount();
            if (read == 0) break;
            char enc_buf[BLOCK_SIZE];
            xor_process(buffer, enc_buf, read, session_key);
            out.write(enc_buf, read);
        }
        out.flush();
        in.close();
        out.close();
    } catch (const std::exception& e) {
        throw std::runtime_error("加密失败: " + std::string(e.what()));
    }
}

// ==================== 文件解密 ====================
void Crypto::decrypt_file(const std::string& src_path, const std::string& dst_path) {
    try {
        fs::path src = fs::u8path(src_path);
        fs::path dst = fs::u8path(dst_path);

        std::ifstream in(src, std::ios::binary);
        if (!in) throw std::runtime_error("加密文件打开失败");

        // 校验魔数
        uint32_t magic;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != MAGIC_NUMBER) throw std::runtime_error("非法加密文件！");

        // 读取并解密会话密钥
        uint32_t sk_len;
        in.read(reinterpret_cast<char*>(&sk_len), sizeof(sk_len));
        std::string enc_sk(sk_len, '\0');
        in.read(&enc_sk[0], sk_len);
        auto session_key = decrypt_session_key(enc_sk);

        // 分块解密
        std::ofstream out(dst, std::ios::binary);
        if (!out) throw std::runtime_error("输出文件打开失败");
        char buffer[BLOCK_SIZE];
        while (true) {
            in.read(buffer, BLOCK_SIZE);
            size_t read = in.gcount();
            if (read == 0) break;
            char dec_buf[BLOCK_SIZE];
            xor_process(buffer, dec_buf, read, session_key);
            out.write(dec_buf, read);
        }
        out.flush();
        in.close();
        out.close();
    } catch (const std::exception& e) {
        throw std::runtime_error("解密失败: " + std::string(e.what()));
    }
}

// 校验加密文件
bool Crypto::is_encrypted_file(const std::string& file_path) {
    try {
        std::ifstream in(fs::u8path(file_path), std::ios::binary);
        uint32_t magic;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        return magic == MAGIC_NUMBER;
    } catch (...) {
        return false;
    }
}

// 自动处理文件
void Crypto::auto_process_file(const std::string& src, const std::string& dst) {
    if (is_encrypted_file(src)) {
        decrypt_file(src, dst);
    } else {
        encrypt_file(src, dst);
    }
}