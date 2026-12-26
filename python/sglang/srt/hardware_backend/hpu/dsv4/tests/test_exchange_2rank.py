import os, sys, torch, torch.distributed as dist, torch.multiprocessing as mp
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[6]))

def worker(rank, world, init_file):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import DistributedBridge
    from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
    register_dsv41_ops()
    bridge = DistributedBridge(tp_group=dist.group.WORLD, pp_group=dist.group.WORLD,
                               tp_rank=rank, pp_rank=rank)
    torch.manual_seed(rank)
    p = torch.full((1, 4), float(rank + 1))
    # exchange: I must receive the OTHER rank's value
    got = bridge.tp2_exchange_peer_current_stream(None, p, torch.empty_like(p))
    assert torch.equal(got, torch.full((1, 4), float(2 - rank))), (rank, got)
    # allreduce: sum of both
    r = torch.empty_like(p)
    bridge.tp2_allreduce_plain_current_stream(None, p.clone(), r)
    assert torch.equal(r, torch.full((1, 4), 3.0)), (rank, r)
    # fused allreduce+residual+rmsnorm
    resid = torch.ones(1, 4); w = torch.ones(1, 4)
    red = torch.empty_like(p); norm = torch.empty_like(p)
    rout = torch.empty_like(p); irms = torch.empty(1, 1)
    bridge.allreduce_residual_rms_norm_current_stream(None, p.clone(), resid, w,
        red, norm, rout, irms, 1e-6)
    expect = torch.full((1, 4), 3.0) + 1.0
    assert torch.equal(rout, expect), (rank, rout)      # 3 + 1 = 4
    assert torch.allclose(irms, torch.rsqrt(expect.pow(2).mean(-1, keepdim=True) + 1e-6), atol=1e-6)
    if rank == 0:
        print("2-rank exchange OK: each rank received the other's buffer")
        print("2-rank allreduce OK: sum = 3")
        print("fused residual+rmsnorm OK: residual_out = 4, inverse_rms matches")
    dist.destroy_process_group()

if __name__ == "__main__":
    init = "/tmp/pg_init"
    for f in (init,):
        if os.path.exists(f): os.remove(f)
    mp.spawn(worker, args=(2, init), nprocs=2, join=True)
    print("\nMULTI-RANK TESTS PASSED")
