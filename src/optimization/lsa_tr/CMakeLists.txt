# 构建 lsa_tr 原生优化扩展并安装至 Python 包。
pybind11_add_module(_lsa_tr wrapper.cpp)
target_link_libraries(_lsa_tr PRIVATE sindre_qpbo_core)
install(TARGETS _lsa_tr LIBRARY DESTINATION sindre_bind/optimization/lsa_tr RUNTIME DESTINATION sindre_bind/optimization/lsa_tr)
install(FILES ../qpbo/vendor/GPL.TXT UPSTREAM.md DESTINATION sindre_bind/optimization/lsa_tr)
