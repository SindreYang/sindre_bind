# 构建 region_push_relabel 原生优化扩展并安装至 Python 包。
find_package(Threads REQUIRED)
pybind11_add_module(_region_push_relabel wrapper.cpp vendor/MemoryManager.cpp)
target_include_directories(_region_push_relabel PRIVATE vendor)
target_compile_definitions(_region_push_relabel PRIVATE NOMINMAX)
target_link_libraries(_region_push_relabel PRIVATE Threads::Threads)
install(TARGETS _region_push_relabel LIBRARY DESTINATION sindre_bind/optimization/region_push_relabel RUNTIME DESTINATION sindre_bind/optimization/region_push_relabel)
install(FILES vendor/README vendor/UPSTREAM.md DESTINATION sindre_bind/optimization/region_push_relabel)
