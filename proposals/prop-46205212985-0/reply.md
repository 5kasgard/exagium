```hypothesis
Family: label-fm (factorization machine with rank-4 pairwise interactions on the expanded feature space).
Why: The Adult dataset has strong feature interactions (e.g., education × occupation, marital-status × relationship) that a linear model cannot capture. A factorization machine models all pairwise interactions via low-rank embeddings, adding only O(d·r·C) parameters and inference work (d=14 fields, r=4, C=2). This should lift accuracy above label-linear's 0.8524 while keeping CPU cost close to linear.
Failure signal: If dev accuracy ≤ 0.8524 or inference cost exceeds label-mlp16, the FM does not justify its complexity here.
```

```python
"""label-fm: Factorization Machine (rank r=4) on expanded features for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format: int32 magic=0x464D4C32, d, r, C; float32 T_linear[d*256*C], T_embed[d*256*C*r], b1[C]."""
import json, math, struct, sys

import numpy as np

R = 4                # FM rank
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Build per-field encoding matrices E_j: (256, k_j)
    enc = []
    for j, t in enumerate(types):
        col = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = col.mean(), col.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None].astype(np.float32))
        else:
            vals = np.unique(col)
            E = np.zeros((256, len(vals)), np.float32)
            E[vals.astype(int), np.arange(len(vals))] = 1.0
            enc.append(E)

    # Offsets into the expanded feature space
    k_list = [E.shape[1] for E in enc]
    k = sum(k_list)
    off = np.cumsum([0] + k_list)

    # Build dense expanded feature matrix Z (n, k)
    n = X.shape[0]
    Z = np.empty((n, k), np.float32)
    for j in range(d):
        Z[:, off[j]:off[j+1]] = enc[j][X[:, j]]

    # Parameters
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    V = (rng.uniform(-1, 1, (k, R, C)) * math.sqrt(6.0 / (k * R))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z = Z[idx]                     # (B, k)
            yy = y[idx]                    # (B,)
            B = len(yy)

            # Forward
            linear = z @ W + b             # (B, C)
            S = np.zeros((B, R, C), np.float32)
            S_sq = np.zeros((B, R, C), np.float32)
            for c in range(C):
                Vc = V[:, :, c]            # (k, R)
                S[:, :, c] = z @ Vc
                S_sq[:, :, c] = (z * z) @ (Vc * Vc)
            interaction = 0.5 * np.sum(S * S - S_sq, axis=1)   # (B, C)
            scores = linear + interaction                        # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = (probs / B).astype(np.float32)        # (B, C)

            # Gradients
            grad_W = z.T @ grad_scores + L2 * W                 # (k, C)
            grad_b = grad_scores.sum(axis=0)                    # (C,)

            grad_V = np.zeros_like(V)
            for c in range(C):
                g = grad_scores[:, c]                           # (B,)
                Sc = S[:, :, c]                                 # (B, R)
                Vc = V[:, :, c]                                 # (k, R)
                # dV = Z.T @ (g[:,None] * Sc) - (Z^2).T @ (g[:,None] * Vc)
                grad_V[:, :, c] = z.T @ (g[:, None] * Sc) - (z * z).T @ (g[:, None] * Vc)
            grad_V += L2 * V

            grads = [grad_W, grad_V, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables T_linear[d,256,C] and T_embed[d,256,C,R]
    T_linear = np.zeros((d, 256, C), np.float32)
    T_embed = np.zeros((d, 256, C, R), np.float32)
    for j in range(d):
        Ej = enc[j]                                  # (256, k_j)
        Wj = W[off[j]:off[j+1]]                      # (k_j, C)
        Vj = V[off[j]:off[j+1]]                      # (k_j, R, C)
        T_linear[j] = Ej @ Wj                        # (256, C)
        for c in range(C):
            for r in range(R):
                T_embed[j, :, c, r] = Ej @ Vj[:, r, c]

    # Write weights.bin
    magic = 0x464D4C32   # 'FML2'
    out = struct.pack("<4i", magic, d, R, C)
    out += T_linear.astype("<f4").tobytes()
    out += T_embed.transpose(0,1,3,2).astype("<f4").tobytes()  # make C innermost? We'll store as [d,256,C,R] -> flatten C then R.
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Weights: magic=0x464D4C32, d, r, C; float32 T_linear[d*256*C], T_embed[d*256*C*r], b1[C].
 * Each input record = d bytes. Output = 1 byte class index. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x464D4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (C < 1 || C > 256 || R < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t sz_linear = (size_t)d * 256 * C;
    size_t sz_embed  = (size_t)d * 256 * C * R;
    size_t expected = 16 + 4 * (sz_linear + sz_embed + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_linear = (const float *)(hd + 4);
    const float *T_embed  = T_linear + sz_linear;
    const float *b1       = T_embed + sz_embed;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *s = malloc(R * sizeof(float));
    float *s_sq = malloc(R * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b1[c];
        memset(s, 0, R * sizeof(float));
        memset(s_sq, 0, R * sizeof(float));

        for (int j = 0; j < d; j++) {
            const float *lin_ptr = T_linear + ((size_t)j * 256 + xi[j]) * C;
            const float *emb_ptr = T_embed + ((size_t)j * 256 + xi[j]) * C * R;
            for (int c = 0; c < C; c++) {
                scores[c] += lin_ptr[c];
                const float *v = emb_ptr + c * R;
                for (int r = 0; r < R; r++) {
                    float val = v[r];
                    s[r] += val;
                    s_sq[r] += val * val;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int r = 0; r < R; r++) inter += s[r] * s[r] - s_sq[r];
            scores[c] += 0.5f * inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```