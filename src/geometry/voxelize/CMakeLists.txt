# libvoxelize 原生扩展：基于上游 Triangle-Box SAT 的 CPU 表面体素化。
pybind11_add_module(_libvoxelize MODULE bindings.cpp)
target_compile_features(_libvoxelize PRIVATE cxx_std_20)
install(TARGETS _libvoxelize LIBRARY DESTINATION sindre_bind/geometry RUNTIME DESTINATION sindre_bind/geometry)
install(FILES LICENSE.tribox2 UPSTREAM.md DESTINATION sindre_bind/licenses/libvoxelize)
