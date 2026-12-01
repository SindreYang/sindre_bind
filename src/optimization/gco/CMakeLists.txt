# 构建 gco 原生优化扩展并安装至 Python 包。
pybind11_add_module(gco wrapper.cpp src/GCoptimization.cpp src/LinkedBlockList.cpp)
target_include_directories(gco PRIVATE src)
# graph.cpp and maxflow.cpp are template implementations included by GCoptimization.h.
install(TARGETS gco LIBRARY DESTINATION sindre_bind/optimization/gco RUNTIME DESTINATION sindre_bind/optimization/gco)
