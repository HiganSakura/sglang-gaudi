# The smallest declaration that satisfies the AOT step seam's interface.
#
# Its purpose is to prove the seam end to end -- declare, compile, serialize,
# configure, launch, read a torch tensor back -- not to compute a layer. The
# chain is a real one (bf16 -> f32 -> bf16) but it is chosen because it needs
# no weights: the seam supplies only `hidden_states` and `positions`, and every
# other tensor in a declaration is currently an input too, so a declaration
# using weights would demand feeds the seam does not have.
#
# That is a real limitation and worth stating rather than working around: a
# step recipe's weights have to be BAKED sections carrying data, which the
# declaration format supports (`is_const`, `data`) and this generator does not
# emit yet. Until it does, step recipes can only contain weightless chains.
#
# Interface, matching aot_step.py:
#   in    hidden_states  (1, 5120) bf16
#   in    positions      (1,) int32      -- declared, not yet consumed
#   out   hidden_states_out (1, 5120) bf16

tensor hidden_states     1x5120  bf16  4
tensor positions         1       i32   5
tensor hidden_states_f32 1x5120  f32   6
tensor hidden_states_out 1x5120  bf16  7

node cast_bf16_to_f32 hidden_states     -> hidden_states_f32
node cast_f32_to_bf16 hidden_states_f32 -> hidden_states_out
