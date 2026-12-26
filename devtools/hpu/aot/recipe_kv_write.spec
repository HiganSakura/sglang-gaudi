# The two KV cache writes, decode.
#
#   swa_layout = swa_paged_decoded_write(swa, kv, positions, positions, decoded_swa, offset)
#   fp4_layout = fp4_paged_decoded_write(main, index, latent, index_latent, slots, rows, decoded_main)
#
# **These mutate their cache inputs in place.** Neither takes the caches as
# outputs; each returns one small i32 tensor -- 16 and 36 wide -- and the caches
# are written through their input access patterns. A recipe that declares them
# has to treat those tensors as state rather than as values, which is unusual
# for a graph and is why they are separated from the compute recipes.
#
# Shapes from deepseek_v41_decoded_kv_gaudi2.cpp, which checks them one by one:
#
#   SWA_PAGED_WRITE  in[0] u8 2-D 528, rows >= 256      the packed SWA ring
#                    in[1] bf16 2-D 512, rows == 1      kv, the new token
#                    in[2] i32 1-D 1                    positions
#                    in[3] i32 1-D 1                    positions again
#                    in[4] bf16 2-D 512, rows 512..2560 decoded_swa mirror
#                    scalar[0] = decoded_offset, %512==0, +512 <= in[4].rows
#                    out[0] i32 1-D 16
#
#   FP4_PAGED_WRITE  in[0] u8 2-D 288                  main, packed
#                    in[1] u8 2-D 68, rows == in[0].rows index, packed
#                    in[2] bf16 2-D 512, rows == 1      latent
#                    in[3] bf16 2-D 128, rows == 1      index_latent
#                    in[4] i32 1-D 1                    slots
#                    in[5] i32 1-D 1                    rows
#                    in[6] bf16 2-D 512, rows 512..2560 decoded_main mirror
#                    out[0] i32 1-D 36
#
# `swa`, `main` and `index` are **u8**, not bf16 -- these rows carry packed
# bytes plus their scale. They probe GLUE_SUCCESS as u8 and fail the glue as
# bf16, and the failure is the generic one.
#
# `swa` is 528 bytes wide rather than 512 because the ring row carries the value
# and its scale; `main` is 288 and `index` 68 for the same reason, which is also
# the 68 the index path's `cache` input wants.
#
# Shapes are TORCH order; the generator reverses them.

tensor swa          256x528 u8    4
tensor kv           1x512   bf16  5
tensor positions    1       i32   6
tensor decoded_swa  512x512 bf16  7
tensor swa_layout   16      i32   8

tensor main         256x288 u8    9
tensor index        256x68  u8   10
tensor latent       1x512   bf16 11
tensor index_latent 1x128   bf16 12
tensor slots        1       i32  13
tensor rows         1       i32  14
tensor decoded_main 512x512 bf16 15
tensor fp4_layout   36      i32  16

node custom_deepseek_v41_swa_paged_decoded_write_bf16_gaudi2 swa,kv,positions,positions,decoded_swa -> swa_layout i32=0
node custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2 main,index,latent,index_latent,slots,rows,decoded_main -> fp4_layout
