"""Lossless distilled Kneser-Ney character n-gram (MAGIC_KNL1): python3 -s -P train.py card.json train.in train.key weights.bin
Trains modified Kneser-Ney identically to label-kn, applies exact bottom-up DP + lossless backoff pruning,
and packs 1/2-gram LUTs + pre-built open-addressed uint64 hash table for len 3..6 suffixes (stdlib only)."""
import json, struct, sys

ORDERS = (3, 4, 5, 6, 7)
TUNE = 0.2
MAGIC_KNL1 = 0x314C4E4B
HASH_MUL = 0x9E3779B97F4A7C15


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def records(path):
    with open(path, "rb") as fh:
        data = fh.read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kn_key(s):
    k = len(s) << 56
    for i, b in enumerate(s):
        k |= (b & 0xFF) << (48 - 8 * i)
    return k


def sequences(card, X, Y):
    to_class = [-1] * 256
    for i, ch in enumerate(card["class_chars"]):
        to_class[ord(ch)] = i
    out = []
    for x, y in zip(X, Y):
        s = tuple(to_class[b] for b in x) + (y[0],)
        if min(s) < 0:
            raise SystemExit("input byte outside the classes")
        out.append(s)
    return out


def counts(seqs, top):
    raw = [dict() for _ in range(top + 1)]
    left = [dict() for _ in range(top + 1)]
    for s in seqs:
        L = len(s)
        for i in range(L):
            for k in range(1, top + 1):
                if i + k > L:
                    break
                g = s[i:i + k]
                raw[k][g] = raw[k].get(g, 0) + 1
                if i > 0:
                    left[k].setdefault(g, set()).add(s[i - 1])
    cont = [{g: len(v) for g, v in left[k].items()} for k in range(top + 1)]
    return raw, cont


def discounts(cnt):
    n = [0, 0, 0, 0, 0]
    for c in cnt.values():
        if c <= 4:
            n[c] += 1
    if min(n[1:5]) == 0:
        return (0.5, 1.0, 1.5)
    y = n[1] / (n[1] + 2 * n[2])
    d = (1 - 2 * y * n[2] / n[1], 2 - 3 * y * n[3] / n[2], 3 - 4 * y * n[4] / n[3])
    return tuple(min(max(v, 0.0), float(k)) for k, v in zip((1, 2, 3), d))


def model(raw, cont, N, C):
    a, gamma = {}, {}
    for k in range(1, N + 1):
        cnt = raw[k] if k == N else cont[k]
        D = discounts(cnt)
        tot, nd = {}, {}
        for g, c in cnt.items():
            h = g[:-1]
            tot[h] = tot.get(h, 0) + c
            nd.setdefault(h, [0, 0, 0])[min(c, 3) - 1] += 1
        for g, c in cnt.items():
            a[g] = max(c - D[min(c, 3) - 1], 0.0) / tot[g[:-1]]
        for h, t in tot.items():
            m = nd[h]
            gamma[h] = (D[0] * m[0] + D[1] * m[1] + D[2] * m[2]) / t
    return a, gamma


def predict(a, gamma, N, C, ctx):
    p = [1.0 / C] * C
    for k in range(1, N + 1):
        h = ctx[len(ctx) - (k - 1):] if k > 1 else ()
        if h not in gamma:
            continue
        g = gamma[h]
        p = [a.get(h + (w,), 0.0) + g * p[w] for w in range(C)]
    best = 0
    for w in range(1, C):
        if p[w] > p[best]:
            best = w
    return best


def distill_and_pack(gamma, a, order, C, vocab_bytes):
    by_h = {}
    for gram, aval in a.items():
        by_h.setdefault(gram[:-1], []).append((gram[-1], float(aval)))
    unif = [1.0 / float(C)] * C
    probs, best_by_ctx = {}, {}
    if () not in gamma:
        probs[()] = list(unif)
        best_by_ctx[()] = 0
    for h in sorted(gamma.keys(), key=lambda x: (len(x), x)):
        if len(h) > order - 1:
            continue
        base = unif
        if h:
            for l in range(len(h) - 1, -1, -1):
                suf = h[len(h) - l:] if l else ()
                if suf in probs:
                    base = probs[suf]
                    break
        gv = float(gamma[h])
        p = [gv * pv for pv in base]
        for w, av in by_h.get(h, ()):
            p[w] = av + p[w]
        probs[h] = p
        b1 = 0
        for w in range(1, C):
            if p[w] > p[b1]:
                b1 = w
        best_by_ctx[h] = b1

    default_cls = best_by_ctx[()]
    kept = {}
    for h in sorted(best_by_ctx.keys(), key=lambda x: (len(x), x)):
        if not h:
            continue
        parent = ()
        for l in range(len(h) - 1, -1, -1):
            suf = h[len(h) - l:] if l else ()
            if suf in best_by_ctx:
                parent = suf
                break
        if best_by_ctx[h] != best_by_ctx[parent]:
            kept[h] = best_by_ctx[h]

    lut1 = [kept.get((c,), default_cls) for c in range(C)]
    lut2 = [kept.get((c1, c2), lut1[c2]) for c1 in range(C) for c2 in range(C)]
    kept_long = sorted((h, pred) for h, pred in kept.items() if 3 <= len(h) <= order - 1)
    if not kept_long:
        tab_size, shift, table = 0, 0, []
    else:
        tab_size = 16
        while tab_size < int(len(kept_long) * 2.1):
            tab_size <<= 1
        shift = 64 - (tab_size.bit_length() - 1)
        mask = tab_size - 1
        table = [0] * tab_size
        for h, pred in kept_long:
            k = kn_key(h)
            idx = ((k * HASH_MUL) & 0xFFFFFFFFFFFFFFFF) >> shift
            while table[idx] != 0:
                idx = (idx + 1) & mask
            table[idx] = k | (pred & 0xFF)
    hdr = struct.pack("<6I", MAGIC_KNL1, order, C, tab_size, shift, default_cls)
    tab_bytes = struct.pack(f"<{len(table)}Q", *table) if table else b""
    return hdr + tab_bytes + bytes(lut1) + bytes(lut2) + bytes(vocab_bytes)


def main():
    with open(sys.argv[1], encoding="utf-8") as fc:
        card = json.load(fc)
    X, Y, out = records(sys.argv[2]), records(sys.argv[3]), sys.argv[4]
    C, seqs = card["classes"], sequences(card, X, Y)
    cut = len(seqs) - int(round(TUNE * len(seqs)))
    raw, cont = counts(seqs[:cut], max(ORDERS))
    best = None
    for N in ORDERS:
        a, gamma = model(raw, cont, N, C)
        acc = sum(predict(a, gamma, N, C, s[:-1]) == s[-1] for s in seqs[cut:]) / (len(seqs) - cut)
        if best is None or acc > best[1]:
            best = (N, acc)
    N = best[0]
    raw, cont = counts(seqs, N)
    a, gamma = model(raw, cont, N, C)
    a_f32 = {k: _f32(v) for k, v in a.items()}
    g_f32 = {k: _f32(v) for k, v in gamma.items()}
    vocab_bytes = bytes(ord(ch) for ch in card["class_chars"])
    blob = distill_and_pack(g_f32, a_f32, N, C, vocab_bytes)
    with open(out, "wb") as f:
        f.write(blob)


if __name__ == "__main__":
    main()
