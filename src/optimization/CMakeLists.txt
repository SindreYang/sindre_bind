# Each optimization backend is independently built and installed.
if(SINDRE_BUILD_GCO)
  add_subdirectory(gco)
endif()

option(SINDRE_BUILD_TRWS "Build TRW-S research optimizer" ON)
if(SINDRE_BUILD_TRWS)
  add_subdirectory(trws)
endif()
