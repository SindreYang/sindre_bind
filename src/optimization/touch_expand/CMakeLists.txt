# 构建 touch_expand 原生优化扩展并安装至 Python 包。
pybind11_add_module(_touch_expand wrapper.cpp vendor/TouchExpand.cpp vendor/maxflow/graph.cpp vendor/maxflow/maxflow.cpp)
target_include_directories(_touch_expand PRIVATE vendor)
target_compile_definitions(_touch_expand PRIVATE NOMINMAX)
install(TARGETS _touch_expand LIBRARY DESTINATION sindre_bind/optimization/touch_expand RUNTIME DESTINATION sindre_bind/optimization/touch_expand)
install(FILES vendor/Readme.txt UPSTREAM.md DESTINATION sindre_bind/optimization/touch_expand)
install(FILES vendor/maxflow/README.TXT DESTINATION sindre_bind/optimization/touch_expand/maxflow)
