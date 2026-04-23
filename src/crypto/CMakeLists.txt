project(crypto)
message(STATUS "[${PROJECT_NAME}] AI密码学模块")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${SINDRE_BIND_PATH}/${PROJECT_NAME})

if(NOT AI_CRYPTO_SOURCE_DIR)
    # 检查常见的位置
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}")
        set(AI_CRYPTO_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    elseif(DEFINED ENV{AI_CRYPTO_SOURCE_DIR})
        set(AI_CRYPTO_SOURCE_DIR $ENV{AI_CRYPTO_SOURCE_DIR})
    else()
        message(STATUS "[${PROJECT_NAME}] 警告: 未找到AI_Crypto源代码")
        message(STATUS "[${PROJECT_NAME}] 请设置 AI_CRYPTO_SOURCE_DIR 或设置环境变量 AI_CRYPTO_SOURCE_DIR")
        message(STATUS "[${PROJECT_NAME}] 示例: cmake -DAI_CRYPTO_SOURCE_DIR=/path/to/ai_crypto ..")
        # 如果源代码不可用，仅编译绑定代码（如果可能）
        set(AI_CRYPTO_SOURCE_DIR "")
    endif()
endif()

# 收集源文件
set(AI_CRYPTO_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/wrapper.cpp)

if(AI_CRYPTO_SOURCE_DIR AND EXISTS "${AI_CRYPTO_SOURCE_DIR}")
    message(STATUS "[${PROJECT_NAME}] 源代码路径: ${AI_CRYPTO_SOURCE_DIR}")
    
    file(GLOB_RECURSE AI_CRYPTO_CORE_SOURCES "${AI_CRYPTO_SOURCE_DIR}/src/crypto.cpp")
    list(APPEND AI_CRYPTO_SOURCES ${AI_CRYPTO_CORE_SOURCES})
    
    # 设置include目录
    include_directories(${AI_CRYPTO_SOURCE_DIR}/include)
    
    message(STATUS "[${PROJECT_NAME}] 已收集AI_Crypto源文件")
else()
    message(STATUS "[${PROJECT_NAME}] AI_Crypto源代码不可用，将跳过此模块的编译")
    message(STATUS "[${PROJECT_NAME}] 如需编译，请提供AI_Crypto源代码")
    return()
endif()

# 创建Python模块
pybind11_add_module(${PROJECT_NAME} ${AI_CRYPTO_SOURCES})

# 编译选项
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /W4 /EHsc)
else()
    target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -fexceptions)
endif()

message(STATUS "[${PROJECT_NAME}] 编译完成")