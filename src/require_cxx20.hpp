// 编译期验证每个 C++ 编译单元的语言标准。
#pragma once
// Visual Studio generators can apply C++ forced includes to C files in a mixed
// target. A C translation unit has no __cplusplus and needs no C++ check.
#if defined(__cplusplus)
#  if defined(_MSVC_LANG)
#    if _MSVC_LANG < 202002L
#      error "sindre_bind requires C++20 for every C++ target"
#    endif
#  elif __cplusplus < 202002L
#    error "sindre_bind requires C++20 for every C++ target"
#  endif
#endif
