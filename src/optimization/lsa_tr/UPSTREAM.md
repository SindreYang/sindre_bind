# LSA-TR (Hamming trust-region variant)

Independent C++ implementation of the mathematical algorithm in Gorelick, Boykov,
Veksler, Ben Ayed and Delong, "Submodularization for Binary Pairwise Energies",
CVPR 2014, Section 2.1, equations (3), (5), Algorithm 1.
https://arxiv.org/abs/1311.1856

Not a byte-for-byte binding of the MATLAB implementation (LSA_TR_v2.03).
Uses a Hamming-distance penalty and a bounded adaptive multiplier, with exact
submodular subproblems solved by QPBO. Uses original cost units and only accepts
strictly decreasing original energies. This is a local approximate solver, not
a global optimality certificate for non-submodular problems.
QPBO source and GPL notice in ../qpbo/vendor.
