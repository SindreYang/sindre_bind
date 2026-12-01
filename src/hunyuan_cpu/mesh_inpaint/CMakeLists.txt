pybind11_add_module(_mesh_inpaint MODULE wrapper.cpp)
install(TARGETS _mesh_inpaint LIBRARY DESTINATION sindre_bind RUNTIME DESTINATION sindre_bind)
