import random

def interleave(xs, keys):
    if len(xs) != len(keys):
        raise ValueError("length mismatch")
    return [v for pair in zip(xs, keys) for v in pair]

def perturb_from(keys, m, alt):
    out = list(keys)
    for i in range(m, len(keys)):
        k = alt(out[i])
        if k == out[i]:
            raise ValueError("alt did not change key")
        out[i] = k
    return out

def lookahead_flag(outs_a, outs_b, m):
    for i in range(m + 1):
        if i >= len(outs_a) or i >= len(outs_b) or outs_a[i] != outs_b[i]:
            return True
    return False

def cuts(n, c, seed):
    r = random.Random(seed)
    return sorted(r.sample(range(n), c))
