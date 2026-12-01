find_package(Threads REQUIRED)
pybind11_add_module(_rasterizer MODULE wrapper.cpp)
target_link_libraries(_rasterizer PRIVATE Threads::Threads)
install(TARGETS _rasterizer LIBRARY DESTINATION sindre_bind RUNTIME DESTINATION sindre_bind)
