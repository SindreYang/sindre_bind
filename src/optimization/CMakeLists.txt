# Each optimization backend is independently built and installed.
if(SINDRE_BUILD_GCO)
  add_subdirectory(gco)
endif()
