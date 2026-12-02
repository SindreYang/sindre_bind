# Upstream

Binding: https://github.com/mworchel/xatlas-python/tree/64bbecad2db3e01767d28f8ad6f41f6fbdb04db3

Core: https://github.com/jpcy/xatlas/tree/f700c7790aaa030e794b52ba7791a05c085faf0c

Core algorithm copied unchanged. Binding patches validate finite inputs, sizes and output access; rename private module, disable file API and copy construction. Public Python adapter checks index type/range before native narrowing. Original license notices retained.
