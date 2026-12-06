```hypothesis
Random Fourier Features (RFF) approximate an RBF kernel, capturing non-linear boundaries in the 8×8 digit space while keeping inference a single matrix multiply + cos + linear layer. With 256 features and gamma tuned on the last 20% of train, it should exceed label-linear's 0.961 dev accuracy at ~2× the inference cost. Failure: dev accuracy ≤ 0.965 or >15k Ir/item.
```
```python
"""RFF family: random Fourier features + linear head for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses gamma on tuning split (last 20%), then trains on all.
Exports: magic 0x52464631, d, D, C, gamma; float32 W_rff[D][d], b_rff[D], W_lin[D][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

D = 256                 # number of random features
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
GAMMA_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]   # RBF kernel bandwidth candidates


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # Encode ordinal features as z-scored floats (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    # Split tuning (last 20% in file order)
    n_tune = n // 5
    Z_tr, Z_tune = Z[:-n_tune], Z[-n_tune:]
    y_tr, y_tune = y[:-n_tune], y[-n_tune:]

    # Helper: train linear head on given RFF features
    def train_head(phi_tr, phi_te, y_tr, y_te):
        n_tr, D_ = phi_tr.shape
        rng = np.random.default_rng(SEED)
        W = (rng.uniform(-1, 1, (D_, C)) * math.sqrt(6.0 / D_)).astype(np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s + BATCH]
                z, yy = phi_tr[idx], y_tr[idx]
                S = z @ W + b
                S -= S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                g = (P / len(yy)).astype(np.float32)
                grads = [z.T @ g + L2 * W, g.sum(0)]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # eval
        S = phi_te @ W + b
        pred = S.argmax(axis=1)
        return float((pred == y_te).mean()), W, b

    # Search gamma on tuning split
    rng = np.random.default_rng(SEED)
    best_gamma, best_acc = 1.0, -1.0
    best_Wrff = best_brff = best_Wlin = best_blin = None

    for gamma in GAMMA_GRID:
        # Sample RFF weights
        W_rff = rng.normal(0.0, math.sqrt(gamma), (D, k)).astype(np.float32)
        b_rff = rng.uniform(0.0, 2 * math.pi, D).astype(np.float32)
        # Compute features
        phi_tr = np.cos(Z_tr @ W_rff.T + b_rff) * math.sqrt(2.0 / D)
        phi_te = np.cos(Z_tune @ W_rff.T + b_rff) * math.sqrt(2.0 / D)
        acc, W_lin, b_lin = train_head(phi_tr, phi_te, y_tr, y_tune)
        if acc > best_acc:
            best_acc, best_gamma = acc, gamma
            best_Wrff, best_brff = W_rff.copy(), b_rff.copy()
            best_Wlin, best_blin = W_lin.copy(), b_lin.copy()

    # Retrain on full data with best gamma
    phi_full = np.cos(Z @ best_Wrff.T + best_brff) * math.sqrt(2.0 / D)
    _, best_Wlin, best_blin = train_head(phi_full, phi_full, y, y)  # eval on train, but we retrain anyway

    # Final training on all data
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = phi_full[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    best_Wlin, best_blin = W, b

    # Export weights
    magic = 0x52464631  # 'RFF1'
    out = struct.pack("<5i", magic, d, D, C, struct.unpack("<i", struct.pack("<f", best_gamma))[0])
    out += best_Wrff.astype("<f4").tobytes()
    out += best_brff.astype("<f4").tobytes()
    out += best_Wlin.astype("<f4").tobytes()
    out += best_blin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* RFF family: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class (argmax).
 * Weights format: int32 magic=0x52464631, d, D, C, gamma_bits; float32 W_rff[D][d], b_rff[D], W_lin[D][C], b_lin[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    float gamma; memcpy(&gamma, &hd[4], 4);
    if (C < 1 || C > 256 || D < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)D * d + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_rff = (const float *)(hd + 5);
    const float *b_rff = W_rff + (long)D * d;
    const float *W_lin = b_rff + D;
    const float *b_lin = W_lin + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * D);
    float *sc  = malloc(sizeof(float) * C);
    float scale = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Compute RFF features: phi = sqrt(2/D) * cos(W_rff * x + b_rff) */
        for (int u = 0; u < D; u++) {
            float sum = b_rff[u];
            const float *w = W_rff + (long)u * d;
            for (int j = 0; j < d; j++) sum += w[j] * (float)xi[j];
            phi[u] = cosf(sum) * scale;
        }

        /* Linear head */
        for (int c = 0; c < C; c++) sc[c] = b_lin[c];
        for (int u = 0; u < D; u++) {
            float fu = phi[u];
            const float *w = W_lin + (long)u * C;
            for (int c = 0; c < C; c++) sc[c] += fu * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```