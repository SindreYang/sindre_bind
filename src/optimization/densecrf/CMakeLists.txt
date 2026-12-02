# 构建原始 DenseCRF 推理及 Python 适配层。
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/vendor/src/densecrf.cpp")
  message(FATAL_ERROR "Prepare pinned DenseCRF with scripts/classic_backends.py densecrf --stage-native")
endif()
set(VENDOR "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
pybind11_add_module(_densecrf binding.cpp
  "${VENDOR}/src/densecrf.cpp"
  "${VENDOR}/src/unary.cpp"
  "${VENDOR}/src/pairwise.cpp"
  "${VENDOR}/src/permutohedral.cpp"
  "${VENDOR}/src/objective.cpp"
  "${VENDOR}/src/labelcompatibility.cpp"
  "${VENDOR}/src/util.cpp")
target_include_directories(_densecrf PRIVATE "${VENDOR}/include")
target_compile_features(_densecrf PRIVATE cxx_std_20)
install(TARGETS _densecrf DESTINATION sindre_bind/optimization)
install(FILES "${VENDOR}/LICENSE.binding" DESTINATION sindre_bind/licenses/densecrf)
