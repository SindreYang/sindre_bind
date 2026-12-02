# 网格属性补全原生扩展构建配置。
pybind11_add_module(_mesh_inpaint MODULE wrapper.cpp)
install(TARGETS _mesh_inpaint LIBRARY DESTINATION sindre_bind/geometry RUNTIME DESTINATION sindre_bind/geometry)
