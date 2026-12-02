# 构建内存重网格及私有 oneTBB 运行库。
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/vendor/CMakeLists.txt")
  message(FATAL_ERROR "Prepare pinned Instant Meshes with scripts/classic_backends.py instant_meshes --stage-native")
endif()
add_subdirectory(vendor)
