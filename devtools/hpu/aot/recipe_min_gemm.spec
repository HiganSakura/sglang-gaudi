# The smallest graph that exercises the in-process compile path: one gemm, three
# tensors, no custom kernels, no declaration-specific questions. If this does
# not compile, nothing about the AOT path will, and if it does, every later
# failure is in something this does not have.
tensor a 128x64   bf16 1
tensor b 128x256  bf16 2
tensor c 64x256   bf16 3

node gemm a,b -> c u8=0 u8=0
