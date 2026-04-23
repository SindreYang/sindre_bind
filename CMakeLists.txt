cmake_minimum_required(VERSION 3.15)
project(sindre_bind)
message(STATUS "[${PROJECT_NAME}] Python/C++混合编程项目 - 开始编译")
message(STATUS "========================================")

############################# 编译配置 ########################################################
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE RelWithDebInfo)

# 输出路径设置 - 所有.pyd/.so输出到outputs/sindre_bind
set(SINDRE_BIND_PATH ${CMAKE_CURRENT_SOURCE_DIR}/outputs/sindre_bind)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/outputs/sindre_bind)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin/)
message(STATUS "[输出路径] Python模块: ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")

# CMake模块路径
set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/CMake/)
if(EXISTS "${CMAKE_MODULE_PATH}/CompileConfig.cmake")
    include(CompileConfig)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

############################# Python配置 ########################################################
message(STATUS "[Python 3.12 配置]")

# 支持Windows和Linux
if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    message(STATUS "[系统] Windows")
    # 优先使用项目本地的Python 3.12
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/py312")
        set(Python3_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/py312")
    endif()
elseif(CMAKE_SYSTEM_NAME MATCHES "Linux")
    message(STATUS "[系统] Linux")
    # 优先使用项目本地的Python 3.12
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/py312_wsl")
        set(Python3_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/py312_wsl")
    endif()
else()
    message(FATAL_ERROR "[错误] 不支持的系统: ${CMAKE_SYSTEM_NAME}，仅支持Windows和Linux")
endif()

find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter Development NumPy)

message(STATUS "[Python版本] ${Python3_VERSION}")
message(STATUS "[Python执行文件] ${Python3_EXECUTABLE}")
message(STATUS "[Python库] ${Python3_LIBRARIES}")
message(STATUS "[NumPy包含路径] ${Python3_NumPy_INCLUDE_DIRS}")




############################# pybind11配置 ########################################################
message(STATUS "[pybind11 配置]")

execute_process(
        COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
)

# 把 pybind11 路径加入 CMake 搜索路径
list(APPEND CMAKE_PREFIX_PATH ${PYBIND11_CMAKE_DIR})
find_package(pybind11 REQUIRED)

message(STATUS "[pybind11] 配置完成")
message(STATUS "========================================")

############################# 编译子库 ########################################################
message(STATUS "[编译模块]")

# 确保输出目录存在
file(MAKE_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})

# 编译MeshFix模块
message(STATUS "[编译meshfix模块]")
add_subdirectory(src/meshfix)

## 编译Crypto模块
message(STATUS "[编译crypto模块]")
add_subdirectory(src/crypto)

# 编译GCO模块
message(STATUS "[编译gco模块]")
add_subdirectory(src/gco)

message(STATUS "[所有模块编译完成]")
message(STATUS "========================================")
