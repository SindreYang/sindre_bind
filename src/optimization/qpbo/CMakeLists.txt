pybind11_add_module(_qpbo wrapper.cpp vendor/QPBO.cpp vendor/QPBO_extra.cpp vendor/QPBO_maxflow.cpp vendor/QPBO_postprocessing.cpp)
target_include_directories(_qpbo PRIVATE vendor)
install(TARGETS _qpbo LIBRARY DESTINATION sindre_bind/optimization/qpbo RUNTIME DESTINATION sindre_bind/optimization/qpbo)
install(FILES vendor/GPL.TXT vendor/UPSTREAM.md DESTINATION sindre_bind/optimization/qpbo)
