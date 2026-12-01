# 构建 qpbo 原生优化扩展并安装至 Python 包。
add_library(sindre_qpbo_core STATIC vendor/QPBO.cpp vendor/QPBO_extra.cpp vendor/QPBO_maxflow.cpp vendor/QPBO_postprocessing.cpp)
target_include_directories(sindre_qpbo_core PUBLIC vendor)
if(SINDRE_BUILD_QPBO)
  pybind11_add_module(_qpbo wrapper.cpp)
  target_link_libraries(_qpbo PRIVATE sindre_qpbo_core)
  install(TARGETS _qpbo LIBRARY DESTINATION sindre_bind/optimization/qpbo RUNTIME DESTINATION sindre_bind/optimization/qpbo)
  install(FILES vendor/GPL.TXT vendor/UPSTREAM.md DESTINATION sindre_bind/optimization/qpbo)
endif()
