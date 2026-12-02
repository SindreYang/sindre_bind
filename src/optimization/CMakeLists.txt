# 统一管理各原生优化后端的构建选项。
# Each optimization backend is independently built and installed.
if(SINDRE_BUILD_GCO)
  add_subdirectory(gco)
endif()

option(SINDRE_BUILD_TRWS "Build TRW-S research optimizer" ON)
if(SINDRE_BUILD_TRWS)
  add_subdirectory(trws)
endif()

option(SINDRE_BUILD_QPBO "Build QPBO research optimizer" ON)
option(SINDRE_BUILD_LSA_TR "Build native LSA-TR research optimizer" ON)
if(SINDRE_BUILD_QPBO OR SINDRE_BUILD_LSA_TR)
  add_subdirectory(qpbo)
endif()
if(SINDRE_BUILD_LSA_TR)
  add_subdirectory(lsa_tr)
endif()

option(SINDRE_BUILD_REGION_PUSH_RELABEL "Build experimental out-of-core grid solver" OFF)
if(SINDRE_BUILD_REGION_PUSH_RELABEL)
  add_subdirectory(region_push_relabel)
endif()

option(SINDRE_BUILD_SRMP "Build SRMP high-order research optimizer" ON)
if(SINDRE_BUILD_SRMP)
  add_subdirectory(srmp)
endif()

option(SINDRE_BUILD_TOUCH_EXPAND "Build TouchExpand narrow-band grid research optimizer" ON)
if(SINDRE_BUILD_TOUCH_EXPAND)
  add_subdirectory(touch_expand)
endif()

# 经典优化后端仅在固定源码已准备时默认启用。
foreach(_backend IN ITEMS densecrf lkh)
  string(TOUPPER "${_backend}" _upper)
  set(_default OFF)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_backend}/vendor")
    set(_default ON)
  endif()
  option(SINDRE_BUILD_${_upper} "Build bundled ${_backend}" ${_default})
  if(SINDRE_BUILD_${_upper})
    add_subdirectory(${_backend})
  endif()
endforeach()
