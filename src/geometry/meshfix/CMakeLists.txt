# 构建 MeshFix 原生扩展。
file(GLOB MESHFIX_SOURCES CONFIGURE_DEPENDS
  src/Algorithms/*.cpp src/Kernel/*.cpp src/Kernel/*.c src/TMesh/*.cpp)
# The standalone CLI contains main() and is deliberately excluded.
pybind11_add_module(meshfix wrapper.cpp ${MESHFIX_SOURCES})
target_compile_features(meshfix PRIVATE cxx_std_20)
target_include_directories(meshfix PRIVATE include/Kernel include/TMesh)
if(MSVC)
  target_compile_definitions(meshfix PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
install(TARGETS meshfix LIBRARY DESTINATION sindre_bind/geometry/meshfix RUNTIME DESTINATION sindre_bind/geometry/meshfix)
