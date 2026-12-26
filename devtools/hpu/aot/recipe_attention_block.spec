# The whole attention block as one graph: front half -> served sparse
# attention -> output tail.
#
# Weights are named by their layer-relative model path so that
# aot_step._resolve reaches them: `weights.wq_a` is a field of
# HpuDsv41LayerWeights, not a module parameter, and a convention that only
# consulted named_parameters() would bind nothing here.
#
# `weights.wo_a` is ONE input, (8192, 512), sliced into eight groups on the
# device. It used to be eight separate host-side tensors, which meant the loader
# had to slice it before binding -- the recipe now does the slicing, so one
# parameter is one input.
#
# The torch dim order decides the slice axis: wo_a is (8192, 512), so its
# Synapse form is [512, 8192] and the group boundary is d1. Slicing d0 would
# take rows of the wrong axis and still compile.
#
# `cache` and `indices` are inputs and not weights: the index path builds them
# in torch, outside any AOT graph. `native_table` and `rope_table` are separate
# because the model uses _rotary_native_table forward and _rotary_table
# inverse.
#
# tokens=1, heads=8, HEAD_DIM=512, groups=8. Shapes are TORCH order.

# The whole attention block as one graph: front half -> served sparse
# attention -> output tail.
#
# The first time the pieces are connected rather than declared side by side, so
# the shapes established in isolation have to meet:
#
#   query (1,8,512) from project_query feeds sparse_attn's q
#   sparse_attn's out feeds the tail's rope_inverse
#   the tail returns (1,5120), the hidden width
#
# `cache` and `indices` are inputs. They are block state built outside by
# index_select and torch.cat over the paged caches, and the index scoring that
# produces the selection is torch-only, so they cannot be part of an AOT graph
# yet. Everything else in the block is here.
#
# `native_table` and `rope_table` are separate: project_query and project_kv use
# _rotary_native_table and the inverse rope in _finish_output uses
# _rotary_table. They are different tensors in the model and are kept separate
# here rather than assumed equal.
#
# Shapes are TORCH order; the generator reverses them.

# tokens=1, heads=8, HEAD_DIM=512, groups=8

tensor hidden_states 1x5120 bf16 4
tensor weights.wq_a 1280x5120 bf16 5
tensor weights.wkv 512x5120 bf16 6
tensor weights.q_norm 1280 bf16 7
tensor weights.wq_b 8192x1280 bf16 8
tensor weights.kv_norm 512 bf16 9
tensor positions 1 i32 10
tensor native_table 512x64 f32 11
tensor cache 2816x512 bf16 12
tensor indices 1x640 i32 13
tensor weights.attn_sink 16 f32 14
tensor scale 1 f32 15
tensor rope_table 512x64 f32 16
tensor weights.wo_a 8192x1024 bf16 17
tensor wo_a_g0 1024x1024 bf16 18
tensor wo_a_g1 1024x1024 bf16 19
tensor wo_a_g2 1024x1024 bf16 20
tensor wo_a_g3 1024x1024 bf16 21
tensor wo_a_g4 1024x1024 bf16 22
tensor wo_a_g5 1024x1024 bf16 23
tensor wo_a_g6 1024x1024 bf16 24
tensor wo_a_g7 1024x1024 bf16 25
tensor weights.wo_b 5120x8192 bf16 26
tensor query_input 1x1280 bf16 27
tensor kv_input 1x512 bf16 28
tensor qr 1x1280 bf16 29
tensor projected 1x4096 bf16 30
tensor projected3 1x8x512 bf16 31
tensor query 1x16x512 bf16 32
tensor kv 1x512 bf16 33
tensor attn_out 1x16x512 bf16 34
tensor maxlogits 1x16 f32 35
tensor lse 1x16 f32 36
tensor rotated 1x16x512 bf16 37
tensor grouped 1x16x512 bf16 38
tensor slice0 1x2x512 bf16 39
tensor flat0 1x1024 bf16 40
tensor proj0 1x1024 bf16 41
tensor slice1 1x2x512 bf16 42
tensor flat1 1x1024 bf16 43
tensor proj1 1x1024 bf16 44
tensor slice2 1x2x512 bf16 45
tensor flat2 1x1024 bf16 46
tensor proj2 1x1024 bf16 47
tensor slice3 1x2x512 bf16 48
tensor flat3 1x1024 bf16 49
tensor proj3 1x1024 bf16 50
tensor slice4 1x2x512 bf16 51
tensor flat4 1x1024 bf16 52
tensor proj4 1x1024 bf16 53
tensor slice5 1x2x512 bf16 54
tensor flat5 1x1024 bf16 55
tensor proj5 1x1024 bf16 56
tensor slice6 1x2x512 bf16 57
tensor flat6 1x1024 bf16 58
tensor proj6 1x1024 bf16 59
tensor slice7 1x2x512 bf16 60
tensor flat7 1x1024 bf16 61
tensor proj7 1x1024 bf16 62
tensor cat1 1x2048 bf16 63
tensor cat2 1x3072 bf16 64
tensor cat3 1x4096 bf16 65
tensor cat4 1x5120 bf16 66
tensor cat5 1x6144 bf16 67
tensor cat6 1x7168 bf16 68
tensor flat 1x8192 bf16 69
tensor out 1x5120 bf16 70

node gemm hidden_states,weights.wq_a -> query_input  u8=0 u8=1
node gemm hidden_states,weights.wkv  -> kv_input     u8=0 u8=1
node custom_deepseek_v41_attention_norm_bf16_gaudi2 query_input,weights.q_norm -> qr f32=1e-20
node gemm qr,weights.wq_b -> projected  u8=0 u8=1
node reshape projected -> projected3
node custom_deepseek_v41_rope_bf16_gaudi2 projected3,positions,native_table -> query
node custom_deepseek_v41_kv_norm_rope_bf16_gaudi2 kv_input,weights.kv_norm,positions,native_table -> kv f32=1e-20 f32=0.001953125
node custom_deepseek_v4_sparse_attn_bf16_gaudi2 query,cache,indices,weights.attn_sink,scale -> attn_out,maxlogits,lse
node custom_deepseek_v41_rope_inverse_bf16_gaudi2 attn_out,positions,rope_table -> rotated
node reshape rotated -> grouped
node slice grouped -> slice0 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=512 i32=2 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice0 -> flat0
node gemm flat0,wo_a_g0 -> proj0   u8=0 u8=1
node slice grouped -> slice1 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=2 i32=0 i32=0 i32=0 i32=512 i32=4 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice1 -> flat1
node gemm flat1,wo_a_g1 -> proj1   u8=0 u8=1
node slice grouped -> slice2 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=4 i32=0 i32=0 i32=0 i32=512 i32=6 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice2 -> flat2
node gemm flat2,wo_a_g2 -> proj2   u8=0 u8=1
node slice grouped -> slice3 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=6 i32=0 i32=0 i32=0 i32=512 i32=8 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice3 -> flat3
node gemm flat3,wo_a_g3 -> proj3   u8=0 u8=1
node slice grouped -> slice4 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=8 i32=0 i32=0 i32=0 i32=512 i32=10 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice4 -> flat4
node gemm flat4,wo_a_g4 -> proj4   u8=0 u8=1
node slice grouped -> slice5 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=10 i32=0 i32=0 i32=0 i32=512 i32=12 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice5 -> flat5
node gemm flat5,wo_a_g5 -> proj5   u8=0 u8=1
node slice grouped -> slice6 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=12 i32=0 i32=0 i32=0 i32=512 i32=14 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice6 -> flat6
node gemm flat6,wo_a_g6 -> proj6   u8=0 u8=1
node slice grouped -> slice7 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=14 i32=0 i32=0 i32=0 i32=512 i32=16 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice7 -> flat7
node gemm flat7,wo_a_g7 -> proj7   u8=0 u8=1
node concat proj0,proj1 -> cat1
node concat cat1,proj2 -> cat2
node concat cat2,proj3 -> cat3
node concat cat3,proj4 -> cat4
node concat cat4,proj5 -> cat5
node concat cat5,proj6 -> cat6
node concat cat6,proj7 -> flat
node gemm flat,weights.wo_b -> out   u8=0 u8=1
node slice weights.wo_a -> wo_a_g0 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=1024 i32=1024 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice weights.wo_a -> wo_a_g1 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=1024 i32=0 i32=0 i32=0 i32=1024 i32=2048 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice weights.wo_a -> wo_a_g2 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=2048 i32=0 i32=0 i32=0 i32=1024 i32=3072 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice weights.wo_a -> wo_a_g3 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=3072 i32=0 i32=0 i32=0 i32=1024 i32=4096 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice weights.wo_a -> wo_a_g4 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=4096 i32=0 i32=0 i32=0 i32=1024 i32=5120 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice weights.wo_a -> wo_a_g5 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=5120 i32=0 i32=0 i32=0 i32=1024 i32=6144 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice weights.wo_a -> wo_a_g6 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=6144 i32=0 i32=0 i32=0 i32=1024 i32=7168 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice weights.wo_a -> wo_a_g7 i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=7168 i32=0 i32=0 i32=0 i32=1024 i32=8192 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
