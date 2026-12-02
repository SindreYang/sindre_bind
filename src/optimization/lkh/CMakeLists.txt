# 构建固定 LKH 源码及 CPython 接口。
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/vendor/SRC/LKHmain.c")
  message(FATAL_ERROR "LKH sources not staged; run scripts/classic_backends.py lkh --workspace <fresh-dir> --stage-lkh")
endif()
file(GLOB LKH_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/vendor/SRC/*.c")
Python_add_library(_lkh MODULE WITH_SOABI vendor/binding.c ${LKH_SOURCES})
target_include_directories(_lkh PRIVATE vendor/SRC/INCLUDE)
target_compile_definitions(_lkh PRIVATE TWO_LEVEL_TREE PYTHON_ERR_HANDLE)
install(TARGETS _lkh DESTINATION sindre_bind/optimization)
install(FILES vendor/LICENSE DESTINATION sindre_bind/licenses/lkh)

# 原生 CPython 导出文档使用 UTF-8，不受 Windows 本地代码页影响。
if(MSVC)
  target_compile_options(_lkh PRIVATE /utf-8)
endif()
