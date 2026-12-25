"""Train one family on one task card and export what the C programs run (PLAN.md, step 1).

python3 transfer/families.py TASK_DIR FAMILY SEED OUT_WEIGHTS
FAMILY: linear | mlp16 | mlp32 | mlp64 | lgn | cp32 | cp128 | cp512 | tree | tree128

Every family sees the same bytes and the same per-feature types, with one shared encoding rule per kind:
  - table families (linear, mlp*): an ordinal byte is z-scored with training mean and sd; a categorical byte is
    one-hot over the values seen in training (an unseen value encodes as all zeros);
  - lgn: an ordinal byte becomes thermometer bits v >= t for t at the training quantiles 0.2, 0.4, 0.6, 0.8
    (duplicates and a threshold at the minimum dropped); a categorical byte becomes one bit v == c for each of
    its (at most 64) most frequent training values.
Training budget, the same rule for every family: epochs = min(100, ceil(600000 / n_train)), minibatch 64,
Adam (TRANSFER_BUDGET_X=4 multiplies the epochs by 4, for the budget check only). Nothing is tuned on the eval split; every hyperparameter below is fixed in PLAN.md before any run.

Exported forms (little-endian):
  table (linear, mlp*): because each feature is one byte, layer 1 (or the linear scores) is a sum of per-feature
    lookups: T[j][v] = W_j^T enc_j(v) for every byte value v. File: int32 magic 0x54424C31, d, H (0 = linear), C;
    float32 T[d][256][W] (W = H, or C for linear), float32 b1[W]; if H > 0: float32 W2[H][C], float32 b2[C].
  lgn: int32 magic 0x4C474E31, d, C, g (gates per class group), U (input bits used), L (layers); U x (int32 j,
    kind 0 = '>=' / 1 = '==', value); per layer: int32 width, then width x (int32 a, b, op). Layer 0 indexes the
    U used input bits; class c scores the popcount of last-layer gates c*g .. c*g+g-1; argmax, first max wins.
  cp*: cp_bytes; tree*: tree_bytes (both below).
Prints one JSON line: family, seed, epochs, train accuracy (of the exported form), sizes, seconds.
Also writes OUT_WEIGHTS + ".pred" (uint8 class per eval item, from a numpy run of the exported form), which the
meter checks against the C program's output byte for byte.
"""
import heapq, json, math, os, struct, sys, time

import numpy as np

QUANTILES = (0.2, 0.4, 0.6, 0.8)
MAX_CATS = 64
SAMPLES = 600000
BUDGET_X = int(os.environ.get("TRANSFER_BUDGET_X", "1"))   # 1 for the main run; 4 for PLAN.md's budget check
MAX_EPOCHS = 100
BATCH = 64
TABLE_LR, TABLE_L2 = 3e-3, 1e-4
LGN_LR, LGN_K, LGN_TAU, LGN_GROUP, LGN_HIDDEN = 0.01, 8, 4.0, 50, (2000, 1000)


def load(task):
    card = json.load(open(f"{task}/card.json"))
    d = card["d"]
    rd = lambda n: np.fromfile(f"{task}/{n}", dtype=np.uint8)
    return card, rd("train.x").reshape(-1, d), rd("train.y").astype(np.int64), rd("eval.x").reshape(-1, d)


def epochs_for(n):
    return BUDGET_X * min(MAX_EPOCHS, math.ceil(SAMPLES / n))


# ---------------------------------------------------------------- table families
def table_encoder(card, X):
    """per feature: a function byte value (0..255) -> encoded vector; returns list of (256, k_j) float arrays."""
    enc = []
    for j, t in enumerate(card["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def encode(enc, X):
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def adam_step(params, grads, state, lr, t):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)


def softmax_grad(S, y):
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
    P[np.arange(len(y)), y] -= 1.0
    return P / len(y)


def train_table(card, X, y, H, seed):
    rng = np.random.default_rng(seed)
    enc = table_encoder(card, X)
    Z = encode(enc, X)
    n, k = Z.shape
    C = card["n_classes"]
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32); b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    ep = epochs_for(n); t = 0
    for _ in range(ep):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ W1 + b1; h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2, yy).astype(np.float32)
                gW2 = h.T @ g + TABLE_L2 * W2; gb2 = g.sum(0)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + TABLE_L2 * W1, gh.sum(0), gW2, gb2]
            else:
                g = softmax_grad(z @ W1 + b1, yy).astype(np.float32)
                grads = [z.T @ g + TABLE_L2 * W1, g.sum(0)]
            t += 1
            adam_step(params, grads, state, TABLE_LR, t)
    # fold into per-feature tables over all 256 byte values
    off, T = 0, []
    for E in enc:
        kj = E.shape[1]
        T.append((E.astype(np.float32) @ W1[off:off + kj]).astype(np.float32))
        off += kj
    T = np.stack(T)  # (d, 256, W)
    model = dict(T=T, b1=b1, W2=params[2] if H else None, b2=params[3] if H else None, H=H, C=C)
    return model, ep


def table_predict(m, X):
    """exactly what infer_table.c computes: float32, sums in feature order, then in hidden-unit order."""
    acc = np.broadcast_to(m["b1"], (len(X), len(m["b1"]))).astype(np.float32).copy()
    for j in range(X.shape[1]):
        acc += m["T"][j][X[:, j]]
    if not m["H"]:
        return acc.argmax(axis=1)
    h = np.maximum(acc, np.float32(0))
    s = np.broadcast_to(m["b2"], (len(X), m["C"])).astype(np.float32).copy()
    for u in range(m["H"]):
        s += h[:, u:u + 1] * m["W2"][u]
    return s.argmax(axis=1)


def table_bytes(m, d):
    W = m["H"] or m["C"]
    out = struct.pack("<4i", 0x54424C31, d, m["H"], m["C"])
    out += m["T"].astype("<f4").tobytes() + m["b1"].astype("<f4").tobytes()
    if m["H"]:
        out += m["W2"].astype("<f4").tobytes() + m["b2"].astype("<f4").tobytes()
    assert m["T"].shape == (d, 256, W)
    return out


# ---------------------------------------------------------------- logic-gate network
# 16 two-input ops as coefficients over [1, a, b, ab] (as in lgn_d)
M = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, -1], [0, 1, 0, 0], [0, 0, 1, -1], [0, 0, 1, 0],
              [0, 1, 1, -2], [0, 1, 1, -1], [1, -1, -1, 1], [1, -1, -1, 2], [1, 0, -1, 0], [1, 0, -1, 1],
              [1, -1, 0, 0], [1, -1, 0, 1], [1, 0, 0, -1], [1, 0, 0, 0]], dtype=np.float32)


def lgn_bits(card, X):
    """list of (j, kind, value): kind 0 means v >= value, kind 1 means v == value."""
    bits = []
    for j, t in enumerate(card["types"]):
        v = X[:, j]
        if t == "ordinal":
            ts = sorted({int(np.quantile(v, q, method="higher")) for q in QUANTILES} - {int(v.min())})
            bits += [(j, 0, tv) for tv in ts]
        else:
            vals, cnt = np.unique(v, return_counts=True)
            keep = vals[np.argsort(-cnt, kind="stable")[:MAX_CATS]]
            bits += [(j, 1, int(c)) for c in sorted(keep)]
    return bits


def apply_bits(bits, X):
    out = np.zeros((len(X), len(bits)), dtype=bool)
    for i, (j, kind, val) in enumerate(bits):
        out[:, i] = X[:, j] >= val if kind == 0 else X[:, j] == val
    return out


def softmax(w):
    e = np.exp(w - w.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def scatter_cols(V, idx, P):
    """sum columns of V (B, n) into P output columns by idx (n,), fast (sort + reduceat)."""
    order = np.argsort(idx, kind="stable")
    si = idx[order]
    starts = np.flatnonzero(np.r_[True, si[1:] != si[:-1]])
    out = np.zeros((V.shape[0], P), dtype=V.dtype)
    out[:, si[starts]] = np.add.reduceat(V[:, order], starts, axis=1)
    return out


def train_lgn(card, X, y, seed):
    rng = np.random.default_rng(seed)
    bits = lgn_bits(card, X)
    B0 = apply_bits(bits, X).astype(np.float32)
    C = card["n_classes"]
    widths = list(LGN_HIDDEN) + [C * LGN_GROUP]
    layers, prev = [], len(bits)
    for w in widths:
        layers.append(dict(ca=rng.integers(0, prev, (w, LGN_K)), cb=rng.integers(0, prev, (w, LGN_K)),
                           lo=rng.standard_normal((w, 16)).astype(np.float32),
                           la=np.zeros((w, LGN_K), np.float32), lb=np.zeros((w, LGN_K), np.float32)))
        prev = w
    params = [L[k] for L in layers for k in ("lo", "la", "lb")]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = len(y); ep = epochs_for(n); t = 0
    for _ in range(ep):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = B0[idx]; cache = []
            for L in layers:
                pa, pb, po = softmax(L["la"]), softmax(L["lb"]), softmax(L["lo"])
                Xa, Xb = x[:, L["ca"]], x[:, L["cb"]]
                a = np.einsum("bwk,wk->bw", Xa, pa); b = np.einsum("bwk,wk->bw", Xb, pb)
                c = po @ M
                cache.append((x, Xa, Xb, a, b, pa, pb, po, c))
                x = c[:, 0] + c[:, 1] * a + c[:, 2] * b + c[:, 3] * (a * b)
            S = x.reshape(len(idx), C, LGN_GROUP).sum(axis=2) / LGN_TAU
            gy = np.repeat(softmax_grad(S, y[idx]).astype(np.float32) / LGN_TAU, LGN_GROUP, axis=1)
            grads = []
            for li in range(len(layers) - 1, -1, -1):
                L = layers[li]
                xin, Xa, Xb, a, b, pa, pb, po, c = cache[li]
                gc = np.stack([gy.sum(0), (gy * a).sum(0), (gy * b).sum(0), (gy * a * b).sum(0)], axis=1)
                gpo = gc @ M.T
                glo = po * (gpo - (po * gpo).sum(1, keepdims=True))
                ga = gy * (c[:, 1] + c[:, 3] * b); gb = gy * (c[:, 2] + c[:, 3] * a)
                gpa = np.einsum("bw,bwk->wk", ga, Xa); gpb = np.einsum("bw,bwk->wk", gb, Xb)
                gla = pa * (gpa - (pa * gpa).sum(1, keepdims=True))
                glb = pb * (gpb - (pb * gpb).sum(1, keepdims=True))
                grads = [glo, gla, glb] + grads
                if li:
                    P = xin.shape[1]
                    Va = (ga[:, :, None] * pa).reshape(len(idx), -1)
                    Vb = (gb[:, :, None] * pb).reshape(len(idx), -1)
                    gy = scatter_cols(Va, L["ca"].ravel(), P) + scatter_cols(Vb, L["cb"].ravel(), P)
            t += 1
            adam_step(params, grads, state, LGN_LR, t)
    net = []
    for L in layers:
        w = len(L["lo"])
        net.append((L["ca"][np.arange(w), L["la"].argmax(1)], L["cb"][np.arange(w), L["lb"].argmax(1)],
                    L["lo"].argmax(1)))
    # keep only input bits the first layer reads, renumbered
    used = sorted(set(net[0][0]) | set(net[0][1]))
    remap = {u: i for i, u in enumerate(used)}
    a0, b0, o0 = net[0]
    net[0] = (np.array([remap[i] for i in a0]), np.array([remap[i] for i in b0]), o0)
    return dict(bits=[bits[u] for u in used], net=net, C=C, g=LGN_GROUP), ep


def OP(k, a, b):
    return [np.zeros_like(a), a & b, a & ~b, a, ~a & b, b, a ^ b, a | b, ~(a | b), ~(a ^ b), ~b, a | ~b, ~a,
            ~a | b, ~(a & b), np.ones_like(a)][k]


def lgn_predict(m, X):
    x = apply_bits(m["bits"], X)
    for ia, ib, ops in m["net"]:
        a, b = x[:, ia], x[:, ib]
        out = np.zeros((len(x), len(ops)), dtype=bool)
        for k in range(16):
            sel = ops == k
            if sel.any():
                out[:, sel] = OP(k, a[:, sel], b[:, sel])
        x = out
    return x.reshape(len(x), m["C"], m["g"]).sum(axis=2).argmax(axis=1)


def lgn_bytes(m, d):
    out = struct.pack("<6i", 0x4C474E31, d, m["C"], m["g"], len(m["bits"]), len(m["net"]))
    out += np.array(m["bits"], dtype="<i4").tobytes()
    for ia, ib, ops in m["net"]:
        out += struct.pack("<i", len(ops)) + np.stack([ia, ib, ops], axis=1).astype("<i4").tobytes()
    return out


# ---------------------------------------------------------------- constraint propagation (CP)
def cp_predict(m, X):
    """Forward-chain Horn rules to a fixed point; return the lowest true class per row, else default."""
    bits, rules, C, default = m["bits"], m["rules"], m["C"], m["default"]
    x = apply_bits(bits, X)
    n, nb = x.shape
    total = max([nb + C] + [h + 1 for _, h in rules] + [a + 1 for b, _ in rules for a in b])
    atoms = np.zeros((n, total), dtype=bool)
    atoms[:, :nb] = x
    for _ in range(len(rules) + 1):
        new = atoms.copy()
        for body, head in rules:
            fire = atoms[:, body].all(axis=1) if body else np.ones(n, dtype=bool)
            new[:, head] = new[:, head] | fire
        if np.array_equal(new, atoms):
            break
        atoms = new
    cls = atoms[:, nb:nb + C]
    pred = np.full(n, default, dtype=int)
    done = np.zeros(n, dtype=bool)
    for c in range(C):
        hit = cls[:, c] & ~done
        pred[hit] = c
        done |= hit
    return pred


def cp_bytes(m, d):
    """Serialize a CP model: header, input bits, then each rule (body length, head, body atoms)."""
    bits, rules = m["bits"], m["rules"]
    out = struct.pack("<6i", 0x43505244, d, m["C"], len(bits), len(rules), m["default"])
    out += np.array(bits, dtype="<i4").tobytes()
    for body, head in rules:
        out += struct.pack("<2i", len(body), head)
        if body:
            out += np.array(body, dtype="<i4").tobytes()
    return out


def tm_predict(m, X):
    """Tsetlin model over lgn_bits. Literal 2i is input bit i, 2i+1 its negation. A clause fires when all its literals hold; an empty one never fires.
    A positive clause adds 1 to its class score when it fires, a negative one subtracts 1. Argmax, lowest index on a tie."""
    B = apply_bits(m["bits"], X)
    L = np.stack([B, ~B], axis=2).reshape(len(X), -1)
    S = np.zeros((len(X), m["C"]), dtype=np.int64)
    for c, pol, lits in m["clauses"]:
        if lits:
            S[:, c] += pol * L[:, lits].all(axis=1)
    return S.argmax(axis=1)


def tm_bytes(m, d):
    """Header (magic, d, C, input bits, clauses), input bits, then each clause: class, polarity, literal count, literals."""
    out = struct.pack("<5i", 0x544D4E31, d, m["C"], len(m["bits"]), len(m["clauses"]))
    out += np.array(m["bits"], dtype="<i4").tobytes()
    for c, pol, lits in m["clauses"]:
        out += struct.pack("<3i", c, pol, len(lits))
        if lits:
            out += np.array(lits, dtype="<i4").tobytes()
    return out


CP_H = 512   # most rules a train_cp model may have (with 32 the family looks 6 points worse on text than it is: PLAN.md, step 2)
CP_SIZES = {"cp32": 32, "cp128": 128, "cp512": 512}


def train_cp(card, X, y, seed):
    """Greedy Horn rules over lgn_bits: each step adds the rule [one or two bits] -> class atom that raises cp_predict's accuracy most."""
    rng = np.random.default_rng(seed)
    bits = lgn_bits(card, X)
    C = card["n_classes"]
    default = int(np.bincount(y).argmax())
    rules = []
    if not bits:
        return dict(bits=bits, rules=rules, C=C, default=default)
    B = apply_bits(bits, X).astype(np.float32)
    nb = B.shape[1]
    low = np.full(len(y), C)                     # lowest class atom on per row, C if none
    twice = np.tri(nb, nb, -1, dtype=bool)       # [a, b] and [b, a] are one rule
    while len(rules) < CP_H:
        # G[c, a, b]: exact change in right answers when the rule [a, b] -> c is added (a = b: one bit). Each row enters one matrix
        # product, not one per class: on text (65 classes, 1,000 bits) a step takes 0.3 s instead of 20 s, with the same numbers.
        now = np.where(low == C, default, low)   # prediction now
        right = now == y
        S = B[right & (low == C)]
        D = S.T @ S                              # right by default: a rule for any other class would spoil them
        lost = np.zeros((nb, nb), np.float32)    # right by a rule of a higher class: a rule for c would spoil them
        G = np.empty((C, nb, nb), np.float32)
        for c in range(C - 1, -1, -1):
            W = B[~right & (y == c) & (low > c)]   # wrong now, right with a rule for c
            G[c] = W.T @ W - lost - (D if c != default else 0)
            S = B[right & (low == c)]
            lost = lost + S.T @ S
        G[:, twice] = -np.inf
        best = G.max()
        if not best > 0:
            break
        cands = np.argwhere(G == best)
        c, a, b = (int(v) for v in cands[rng.integers(len(cands))])
        rules.append([[a] if a == b else [a, b], nb + c])
        fire = B[:, a] * B[:, b] > 0             # rows where the new rule's body holds
        low = np.where(fire, np.minimum(low, c), low)
    return dict(bits=bits, rules=rules, C=C, default=default)


# ---------------------------------------------------------------- one decision tree (PLAN.md, step 3)
TREE_MAX = 2048                                 # most leaves a tree may choose for itself
TREE_SIZES = {"tree": None, "tree128": 128}     # leaves; None: chosen inside the training rows


def tree_split(X, y, C, cat):
    """(gain, (column, lo, span)) of the test on one byte that lowers Gini impurity x rows the most, or None if none lowers it.
    A test asks whether lo <= byte <= lo + span: "byte <= v" on every column, "byte == v" on a categorical one."""
    n, d = X.shape
    tot = np.bincount(y, minlength=C).astype(np.float64)
    if tot.max() == n:
        return None
    V = int(X.max()) + 1
    at = (X.astype(np.int64) + np.arange(d) * V) * C + y[:, None]
    H = np.bincount(at.ravel(), minlength=d * V * C).reshape(d, V, C).astype(np.float64)   # rows with byte v in column j, by class
    best = (1e-9, None)
    for equal, cols in ((False, np.arange(d)), (True, np.flatnonzero(cat))):
        if not len(cols):
            continue
        inside = H[cols] if equal else H.cumsum(axis=1)
        a = inside.sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = (inside ** 2).sum(axis=2) / a + ((tot - inside) ** 2).sum(axis=2) / (n - a) - (tot ** 2).sum() / n
        g[(a == 0) | (a == n)] = -1.0
        k = int(g.argmax())
        if g.flat[k] > best[0]:
            j, v = divmod(k, V)
            best = (float(g.flat[k]), (int(cols[j]), v, 0) if equal else (j, 0, v))
    return best if best[1] else None


def tree_inside(X, test):
    j, lo, span = test
    return (X[:, j] >= lo) & (X[:, j] <= lo + span)


def tree_grow(X, y, C, cat, leaves):
    """Best first: the leaf whose best split gains the most is split next, until there are that many leaves or no split gains.
    So a tree with fewer leaves is the first part of one with more. Returns the splits in order: (node, test, inside, outside)."""
    rows, heap, splits = {0: np.arange(len(y))}, [], []

    def look(k):
        s = tree_split(X[rows[k]], y[rows[k]], C, cat)
        if s:
            heapq.heappush(heap, (-s[0], k, s[1]))
    look(0)
    while heap and len(splits) + 1 < leaves:
        _, k, test = heapq.heappop(heap)
        r, a, b = rows.pop(k), 2 * len(splits) + 1, 2 * len(splits) + 2
        on = tree_inside(X[r], test)
        rows[a], rows[b] = r[on], r[~on]
        splits.append((k, test, a, b))
        look(a)
        look(b)
    return splits


def tree_model(splits, X, y, C):
    """Leaves get the most frequent class of their training rows; nodes keep the order of the splits, so a child comes after its parent."""
    rows, at = {0: np.arange(len(y))}, {k: i for i, (k, _, _, _) in enumerate(splits)}
    for k, test, a, b in splits:
        r = rows.pop(k)
        on = tree_inside(X[r], test)
        rows[a], rows[b] = r[on], r[~on]
    ref = lambda k: at[k] if k in at else ~int(np.bincount(y[rows[k]], minlength=C).argmax())
    return dict(root=ref(0), nodes=[(*test, ref(a), ref(b)) for _, test, a, b in splits], C=C)


def tree_predict(m, X):
    k = np.full(len(X), m["root"], dtype=np.int64)
    T = np.array(m["nodes"], dtype=np.int64).reshape(-1, 5)
    while (k >= 0).any():
        on = np.flatnonzero(k >= 0)
        t = T[k[on]]
        v = X[on, t[:, 0]]
        k[on] = np.where((v >= t[:, 1]) & (v <= t[:, 1] + t[:, 2]), t[:, 3], t[:, 4])
    return ~k


def tree_size(splits, X, y, C, V, yv):
    """The number of leaves with the most right answers on (V, yv), of all sizes these splits pass through; the smallest one on a tie."""
    top = lambda r: int(np.bincount(y[r], minlength=C).argmax())
    rows, held = {0: np.arange(len(y))}, {0: np.arange(len(yv))}
    right = {0: int((yv == top(rows[0])).sum())}
    now = right[0]
    best = (now, -1)
    for n, (k, test, a, b) in enumerate(splits, 2):
        r, h = rows.pop(k), held.pop(k)
        on, hon = tree_inside(X[r], test), tree_inside(V[h], test)
        now -= right.pop(k)
        for c, rc, hc in ((a, r[on], h[hon]), (b, r[~on], h[~hon])):
            rows[c], held[c] = rc, hc
            right[c] = int((yv[hc] == top(rc)).sum())
            now += right[c]
        best = max(best, (now, -n))
    return -best[1]


def train_tree(card, X, y, seed, leaves=None):
    """One decision tree on the raw bytes. With leaves=None it chooses its size inside the training rows: a tree grown on four fifths of them
    (drawn with the seed) is scored on the last fifth after every split, and one with the best number of leaves is grown on all rows."""
    C, cat = card["n_classes"], np.array([t == "categorical" for t in card["types"]])
    if leaves is None:
        p, cut = np.random.default_rng(seed).permutation(len(y)), len(y) * 8 // 10
        a, b = np.sort(p[:cut]), np.sort(p[cut:])
        leaves = tree_size(tree_grow(X[a], y[a], C, cat, TREE_MAX), X[a], y[a], C, X[b], y[b])
    return tree_model(tree_grow(X, y, C, cat, leaves), X, y, C)


def tree_bytes(m, d):
    """int32 magic 0x54524545, d, C, nodes n, root; n x (int32 column, lo, span, child inside, child outside); a child < 0 is the leaf ~child."""
    return (struct.pack("<5i", 0x54524545, d, m["C"], len(m["nodes"]), m["root"])
            + np.array(m["nodes"], dtype="<i4").reshape(-1, 5).tobytes())


def main():
    task, fam, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    card, X, y, EX = load(task)
    t0 = time.time()
    if fam == "lgn":
        m, ep = train_lgn(card, X, y, seed)
        blob, pred, ptr = lgn_bytes(m, card["d"]), lgn_predict(m, EX), lgn_predict(m, X)
        size = dict(input_bits=len(m["bits"]), gates=int(sum(len(o) for _, _, o in m["net"])))
    elif fam in CP_SIZES:
        global CP_H
        CP_H = CP_SIZES[fam]
        m, ep = train_cp(card, X, y, seed), None
        blob, pred, ptr = cp_bytes(m, card["d"]), cp_predict(m, EX), cp_predict(m, X)
        size = dict(input_bits=len(m["bits"]), rules=len(m["rules"]))
    elif fam in TREE_SIZES:
        m, ep = train_tree(card, X, y, seed, TREE_SIZES[fam]), None
        blob, pred, ptr = tree_bytes(m, card["d"]), tree_predict(m, EX), tree_predict(m, X)
        size = dict(leaves=len(m["nodes"]) + 1)
    else:
        H = {"linear": 0, "mlp16": 16, "mlp32": 32, "mlp64": 64}[fam]
        m, ep = train_table(card, X, y, H, seed)
        blob, pred, ptr = table_bytes(m, card["d"]), table_predict(m, EX), table_predict(m, X)
        size = dict(hidden=H, table_floats=int(m["T"].size))
    open(out, "wb").write(blob)
    pred.astype(np.uint8).tofile(out + ".pred")
    print(json.dumps(dict(task=card["task"], family=fam, seed=seed, epochs=ep, budget_x=BUDGET_X,
                          train_accuracy=round(float((ptr == y).mean()), 6), bytes=len(blob),
                          seconds=round(time.time() - t0, 1), **size)))


if __name__ == "__main__":
    main()
