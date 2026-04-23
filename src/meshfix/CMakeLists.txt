project(meshfix)
message(STATUS "[${PROJECT_NAME}] MeshFix网格修复模块")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${SINDRE_BIND_PATH}/${PROJECT_NAME})
# MeshFix源文件配置
# 用户可以通过以下方式配置源文件位置：
# 方式1: 设置环境变量 MESHFIX_SOURCE_DIR
# 方式2: 修改此CMakeLists.txt中的MESHFIX_SOURCE_DIR
# 方式3: 在cmake命令中使用 -DMESHFIX_SOURCE_DIR=/path/to/meshfix

if(NOT MESHFIX_SOURCE_DIR)
    # 检查常见的位置
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}")
        set(MESHFIX_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    elseif(DEFINED ENV{MESHFIX_SOURCE_DIR})
        set(MESHFIX_SOURCE_DIR $ENV{MESHFIX_SOURCE_DIR})
    else()
        message(STATUS "[${PROJECT_NAME}] 警告: 未找到MeshFix源代码")
        message(STATUS "[${PROJECT_NAME}] 请设置 MESHFIX_SOURCE_DIR 或设置环境变量 MESHFIX_SOURCE_DIR")
        message(STATUS "[${PROJECT_NAME}] 示例: cmake -DMESHFIX_SOURCE_DIR=/path/to/meshfix ..")
        # 如果源代码不可用，仅编译绑定代码（如果可能）
        set(MESHFIX_SOURCE_DIR "")
    endif()
endif()

# 收集源文件
set(MESHFIX_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/wrapper.cpp)

if(MESHFIX_SOURCE_DIR AND EXISTS "${MESHFIX_SOURCE_DIR}")
    message(STATUS "[${PROJECT_NAME}] 源代码路径: ${MESHFIX_SOURCE_DIR}")
    
    file(GLOB_RECURSE Algorithms_src "${MESHFIX_SOURCE_DIR}/src/Algorithms/*.cpp")
    file(GLOB_RECURSE Kernel_src "${MESHFIX_SOURCE_DIR}/src/Kernel/*.cpp" "${MESHFIX_SOURCE_DIR}/src/Kernel/*.c")
    file(GLOB_RECURSE TMesh_src "${MESHFIX_SOURCE_DIR}/src/TMesh/*.cpp")
    file(GLOB_RECURSE MeshFix_src "${MESHFIX_SOURCE_DIR}/src/MeshFix/*.cpp")
    
    list(APPEND MESHFIX_SOURCES ${Algorithms_src} ${Kernel_src} ${TMesh_src} ${MeshFix_src})
    
    # 设置include目录
    include_directories(${MESHFIX_SOURCE_DIR}/include/Kernel)
    include_directories(${MESHFIX_SOURCE_DIR}/include/TMesh)
    
    message(STATUS "[${PROJECT_NAME}] 已收集MeshFix源文件")
else()
    message(STATUS "[${PROJECT_NAME}] MeshFix源代码不可用，将跳过此模块的编译")
    message(STATUS "[${PROJECT_NAME}] 如需编译，请提供MeshFix源代码")
    return()
endif()

# 异常处理包装
set(MESHFIX_WITH_EXCEPTION_HANDLING ON)

# 创建Python模块
pybind11_add_module(meshfix ${MESHFIX_SOURCES})

# 编译选项
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /W4 /EHsc)
else()
    target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -fexceptions)
endif()

message(STATUS "[${PROJECT_NAME}] 编译完成")