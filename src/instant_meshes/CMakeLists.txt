if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/vendor/CMakeLists.txt")
  message(FATAL_ERROR "Prepare pinned Instant Meshes with scripts/classic_backends.py instant_meshes --stage-native")
endif()
# Legacy TBB and Eigen in the reference binding need a separate C++17 target
# until their C++20 compatibility is established.
add_subdirectory(vendor)
