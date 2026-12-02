# 构建 xatlas 原生 UV 参数化绑定。
find_package(Threads REQUIRED)
pybind11_add_module(_xatlas binding/module.cpp binding/atlas.cpp binding/options.cpp binding/utils.cpp core/xatlas.cpp)
target_compile_features(_xatlas PRIVATE cxx_std_20)
target_include_directories(_xatlas PRIVATE core)
target_link_libraries(_xatlas PRIVATE Threads::Threads)
install(TARGETS _xatlas DESTINATION sindre_bind/geometry)
install(FILES LICENSE.binding LICENSE.core DESTINATION sindre_bind/licenses/xatlas)
