# TRW-S 1.3

Vladimir Kolmogorov, 2005. Microsoft Research Shared Source license; non-commercial research use only. See LICENSE.TXT.

Source mirror: https://github.com/fengpanhe/TRW-S
Pinned commit: 6030465bd29ec16a9936cfdf2479a7ddca201c19
Author homepage: https://pub.ista.ac.at/~vnk/software.html

Only the General/Potts implementation needed for the binding is included; original notices retained.
Modified 2026-12-01: remove unused type instantiations, make error messages const-correct and throw rather than exit, correct array deallocation, align pool allocations and avoid pointer overflow in pool bounds checks, guard isolated-node division and silence unconditional graph construction logs.

2026-12-01: fix incorrect resetting of the running Potts message minimum from uninitialized scratch memory.

C++20 compatibility: remove the redundant template argument list from the destructor definition (no algorithm change).
