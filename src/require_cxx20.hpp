#pragma once
// Compile-time guard for every C++ translation unit, including third-party targets.
#if defined(_MSVC_LANG)
#  if _MSVC_LANG < 202002L
#    error "sindre_bind requires C++20 for every C++ target"
#  endif
#elif __cplusplus < 202002L
#  error "sindre_bind requires C++20 for every C++ target"
#endif
