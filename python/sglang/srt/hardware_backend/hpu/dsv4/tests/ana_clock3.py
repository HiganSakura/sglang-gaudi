"""TP launch skew per stage from the device-clock files: for each cycle in [frac0, frac1), replay_in(tp1) - replay_in(tp0)
and replay_submitted(tp1) - replay_submitted(tp0), per PP stage; also the step length per rank.  argv: dir frac0 frac1"""
import sys, glob, statistics
d, f0, f1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
def load(pp, tp):
    out = []
    for line in open(f"{d}/clock_pp{pp}tp{tp}.txt"):
        p = line.split()
        if len(p) == 2: out.append((float(p[0]), p[1]))
    return out
for pp in (0, 1):
    a, b = load(pp, 0), load(pp, 1)
    ins = {tp: [t for t, l in ev if l == "replay_in"] for tp, ev in ((0, a), (1, b))}
    subs = {tp: [t for t, l in ev if l == "replay_submitted"] for tp, ev in ((0, a), (1, b))}
    n = min(len(ins[0]), len(ins[1]), len(subs[0]), len(subs[1]))
    lo, hi = int(n * f0), int(n * f1)
    # align by nearest: assume same count/order of steps on both TP ranks
    skew_in = [1e3 * (ins[1][i] - ins[0][i]) for i in range(lo, hi)]
    skew_sub = [1e3 * (subs[1][i] - subs[0][i]) for i in range(lo, hi)]
    step0 = [1e3 * (subs[0][i] - ins[0][i]) for i in range(lo, hi)]
    step1 = [1e3 * (subs[1][i] - ins[1][i]) for i in range(lo, hi)]
    q = lambda v: f"med {statistics.median(v):6.2f} p10 {sorted(v)[int(len(v)*.1)]:6.2f} p90 {sorted(v)[int(len(v)*.9)]:6.2f}"
    print(f"pp{pp}: cycles {hi-lo}; replay_in skew tp1-tp0 [{q(skew_in)}] ms; replay_submitted skew [{q(skew_sub)}]")
    print(f"      step tp0 [{q(step0)}]  step tp1 [{q(step1)}]")
