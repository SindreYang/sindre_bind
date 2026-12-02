# PyMCubes 等值面提取原生扩展构建配置。
pybind11_add_module(_pymcubes MODULE bindings.cpp upstream/marchingcubes.cpp)
install(TARGETS _pymcubes LIBRARY DESTINATION sindre_bind/geometry RUNTIME DESTINATION sindre_bind/geometry)
install(FILES upstream/LICENSE DESTINATION sindre_bind/licenses RENAME PyMCubes.txt)
