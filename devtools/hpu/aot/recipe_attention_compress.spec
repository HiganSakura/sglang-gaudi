# The attention block's compression step, decode path, from
# attention.py::PagedCSA2Attention._compress with ratio == 2 and one position.
#
#   value_f32 = cast(value, f32)
#   kv        = gemm(value_f32, compressor_wkv)    -- F.linear(value.float(), w)
#   score     = gemm(value_f32, compressor_wgate)
#   latent    = compressor_pair(kv_history, score_history, kv, score, positions)
#
# _project_compressor_input takes the unfused branch: it casts the hidden state
# to f32 and runs two F.linear calls, and the captured call in
# op_shapes_decode.txt agrees -- compressor_pair receives
# (8,512), (8,512), (1,512), (1,512), (1,) all f32.
#
# compressor_pair's output is bf16, not f32: the glue's output access pattern
# gives it one feature row, and probing it with a bf16 output returns
# GLUE_SUCCESS while the model then casts it with .to(value.dtype) -- value
# being bf16. The probe is the authority here, not the symmetry of the inputs.
#
# The `positions` argument is the only input to compressor_pair that is not a
# feature: it indexes the history ring.
#
# Shapes are TORCH order; the generator reverses them into Synapse order.

tensor value            1x5120   bf16  4
tensor value_f32        1x5120   f32   5
tensor compressor_wkv   512x5120 f32   6
tensor compressor_wgate 512x5120 f32   7
tensor kv_history       8x512    f32   8
tensor score_history    8x512    f32   9
tensor positions        1        i32   10

tensor kv     1x512  f32   11
tensor score  1x512  f32   12
tensor latent 1x512  bf16  13

node cast_bf16_to_f32 value -> value_f32
node gemm value_f32,compressor_wkv   -> kv     u8=0 u8=1
node gemm value_f32,compressor_wgate -> score  u8=0 u8=1
node custom_deepseek_v41_compressor_pair_bf16_gaudi2 kv_history,score_history,kv,score,positions -> latent
