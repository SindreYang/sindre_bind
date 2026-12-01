# 构建 trws 原生优化扩展并安装至 Python 包。
pybind11_add_module(_trws wrapper.cpp vendor/MRFEnergy.cpp)
target_include_directories(_trws PRIVATE vendor)
install(TARGETS _trws LIBRARY DESTINATION sindre_bind/optimization/trws RUNTIME DESTINATION sindre_bind/optimization/trws)
install(FILES vendor/LICENSE.TXT vendor/UPSTREAM.md DESTINATION sindre_bind/optimization/trws)
