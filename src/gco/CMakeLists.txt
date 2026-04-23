project(gco)
message(STATUS "[${PROJECT_NAME}] GCO Graph Cut Optimization模块")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${SINDRE_BIND_PATH}/${PROJECT_NAME})
# 源文件路径
set(GCO_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(GCO_SRC_DIR ${GCO_DIR}/src)
set(GCO_BINDING_DIR ${GCO_DIR})

# 收集GCO核心源文件
file(GLOB GCO_CORE_SOURCES
    ${GCO_SRC_DIR}/graph.cpp
    ${GCO_SRC_DIR}/maxflow.cpp
    ${GCO_SRC_DIR}/LinkedBlockList.cpp
    ${GCO_SRC_DIR}/GCoptimization.cpp
)

# 收集绑定文件
set(GCO_BINDING_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/wrapper.cpp
)

# 设置include目录
include_directories(${GCO_SRC_DIR})
include_directories(${GCO_DIR}/src)

# 创建Python模块
pybind11_add_module(${PROJECT_NAME} 
    ${GCO_CORE_SOURCES}
    ${GCO_BINDING_SOURCES}
)

# 设置编译选项
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /W4)
else()
    target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra)
endif()

message(STATUS "[${PROJECT_NAME}] 编译完成")