/**********************************************************************
Copyright (c) 2026 Habana Labs. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the conditions in the project
license are met.
********************************************************************/

// Rings a layer's doorbell with the sequence number the publish kernel returned. Depending on the publish's output
// makes this a separate node that starts only once the publish completed, so a host that reads the sequence number
// in the doorbell reads a complete mailbox (kernels/deepseek_v41_host_publish_gaudi2.c). One member.
//   token: int32[64], [0] the sequence number; doorbell: int32[64] (the layer's row of every layer's doorbells);
//   output: int32[64], [0] = the sequence number, the wait kernel's target.
void main(tensor token, tensor doorbell, tensor token_out)
{
    const int5 origin = {0, 0, 0, 0, 0};
    const int sequence = s_i32_ld_g(gen_addr(origin, token), SW_L0CS);
    v_i32_st_tnsr(origin, doorbell, (int64)sequence);
    s_i32_st_g(gen_addr(origin, token_out), sequence);
}
