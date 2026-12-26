# A step recipe with a real weight in it, so the seam has something to bind.
#
# The weight is `attention_norm.weight`, named in the recipe exactly as the
# model names the parameter. That naming IS the mechanism: a recipe tensor
# named after a model parameter is that parameter, and the seam uploads it once
# and keeps it resident; everything else the recipe does not produce is an
# activation, supplied per step.
#
# The computation is the attention RMSNorm, which makes this checkable: the
# output should be x / rms(x) * weight, so the numeric check is a few lines of
# numpy rather than a reference implementation.
#
# eps is the model's 1e-6 here; the checkpoint's rms_norm_eps is 1e-20, which
# the glue accepts and which is numerically awkward to check against. This is a
# seam test, not a fidelity test -- the value is passed through unchanged.
#
# Interface, matching aot_step.py:
#   in    hidden_states        (1, 5120) bf16
#   in    positions            (1,) int32          -- declared, not consumed
#   in    attention_norm.weight (5120,) bf16       -- bound once, not fed
#   out   hidden_states_out    (1, 5120) bf16

tensor hidden_states         1x5120  bf16  4
tensor positions             1       i32   5
tensor attention_norm.weight 5120    bf16  6
tensor hidden_states_out     1x5120  bf16  7

node custom_deepseek_v41_attention_norm_bf16_gaudi2 hidden_states,attention_norm.weight -> hidden_states_out f32=1e-6
