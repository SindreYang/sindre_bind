/**
 * @file exception_wrapper.h
 * @brief C++ 异常包装器，用于保护Python与C++之间的调用
 * @author sindre
 * @date 2026/04/21
 * 
 * 本文件提供宏和函数来安全地包装C++函数，防止C++异常
 * 穿过Python边界造成崩溃。
 */

#ifndef SINDRE_BIND_EXCEPTION_WRAPPER_H
#define SINDRE_BIND_EXCEPTION_WRAPPER_H

#include <pybind11/pybind11.h>
#include <exception>
#include <stdexcept>
#include <string>
#include <iostream>

namespace py = pybind11;

/**
 * @namespace sindre::exception_wrapper
 * @brief 异常处理工具命名空间
 */
namespace sindre::exception_wrapper {

/**
 * @class CppException
 * @brief C++异常包装器
 * 
 * 用于将C++异常转换为Python异常，防止程序崩溃
 */
class CppException {
public:
    /**
     * @brief 处理标准异常
     * @param e 标准异常引用
     * @throw py::runtime_error 转换后的Python运行时错误
     */
    static void handle_std_exception(const std::exception& e) {
        std::string error_msg = std::string("C++ 异常: ") + e.what();
        std::cerr << "[ERROR] " << error_msg << std::endl;
        throw std::runtime_error(error_msg);
    }

    /**
     * @brief 处理未知异常
     * @throw py::runtime_error 未知异常信息
     */
    static void handle_unknown_exception() {
        std::string error_msg = "发生未知的C++异常";
        std::cerr << "[ERROR] " << error_msg << std::endl;
        throw std::runtime_error(error_msg);
    }

    /**
     * @brief 安全执行C++函数
     * @tparam Func 函数类型
     * @param func 要执行的函数
     * @param args 函数参数
     * @return 函数返回值
     */
    template<typename Func, typename... Args>
    static auto safe_call(Func func, Args&&... args) -> decltype(func(std::forward<Args>(args)...)) {
        try {
            return func(std::forward<Args>(args)...);
        } catch (const std::exception& e) {
            handle_std_exception(e);
        } catch (...) {
            handle_unknown_exception();
        }
    }
};

/**
 * @brief 宏定义：安全函数调用包装器
 * 
 * 使用方法：
 * @code
 * SAFE_CALL({
 *     // 可能抛出异常的代码
 *     some_risky_function();
 * })
 * @endcode
 */
#define SAFE_CALL(code) \
    try { \
        code; \
    } catch (const std::exception& e) { \
        sindre::exception_wrapper::CppException::handle_std_exception(e); \
    } catch (...) { \
        sindre::exception_wrapper::CppException::handle_unknown_exception(); \
    }

} // namespace sindre::exception_wrapper

#endif // SINDRE_BIND_EXCEPTION_WRAPPER_H