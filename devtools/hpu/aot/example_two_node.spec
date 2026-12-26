# Two chained adds: out = (a + b) + c. The smallest graph that is more than
# one node, used to prove the declaration path assembles as well as compiles.
tensor a   4x4  f32  4
tensor b   4x4  f32  5
tensor c   4x4  f32  6
tensor mid 4x4  f32  7
tensor out 4x4  f32  8

node add_f32 a,b -> mid
node add_f32 mid,c -> out
