```hypothesis
Family: label-fm (Factorization Machine). Adult has strong feature interactions (education×occupation, marital-status×relationship, capital-gain×hours) that linear models miss. FM adds pairwise interactions via low-rank embeddings (k=8), adding ~230KB weights. Inference is O(d·k·C) ≈ 224 FLOPs/item, faster than GBDT. If dev accuracy doesn't exceed label-linear by ≥0.5 pp (i.e., <0.857), interactions aren't capturing signal here.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via low-rank embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encoding per card: ordinal z-scored, categorical one-hot over training values (255=unseen gets zero).
Linear: per-byte lookup tables T_lin[d][256][C], bias b_lin[C].
FM: embeddings E[d][256][k][C] (k=8). Logit_c = linear_c + 0.5*sum_f((sum_j E_jvjfc)^2 - sum_j E_jvjfc^2).
Adam lr=3e-3, L2=1e-4 on linear, L2=1e-3 on embeddings, minibatch=64, epochs=min(100, ceil(600000/n)).
Exported: magic=0x464D31, d, k, C; float32 T_lin[d*256*C], b_lin[C], E[d*256*k*C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2_LIN, L2_FM, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 1e-3, 64, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build linear encodings (same as label-linear)
    enc_lin = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc_lin.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc_lin.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc_lin)], axis=1).astype(np.float32)
    n, k_lin = Z.shape

    # FM embeddings: per feature, per byte value, per factor, per class
    # Shape: (d, 256, K, C)
    E = (rng.normal(0, 0.01, (d, 256, K, C)) * math.sqrt(1.0 / K)).astype(np.float32)

    # Linear weights: (k_lin, C), bias (C,)
    W_lin = (rng.uniform(-1, 1, (k_lin, C)) * math.sqrt(6.0 / k_lin)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    # Adam state
    params = [W_lin, b_lin, E]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, k_lin)
            xb = X[idx]         # (B, d)
            yy = y[idx]         # (B,)

            # Forward
            lin = z @ W_lin + b_lin                      # (B, C)
            # FM part: for each class, each factor
            # S_fc = sum_j E[j, xb_j, f, c]  -> (B, K, C)
            # Q_fc = sum_j E[j, xb_j, f, c]^2
            S = np.zeros((len(idx), K, C), np.float32)
            Q = np.zeros((len(idx), K, C), np.float32)
            for j in range(d):
                vals = xb[:, j]  # (B,)
                Sj = E[j, vals]  # (B, K, C)
                S += Sj
                Q += Sj * Sj
            fm = 0.5 * ((S * S - Q).sum(axis=1))       # (B, C)
            logits = lin + fm

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)    # (B, C)

            # Gradients
            gW_lin = z.T @ g + L2_LIN * W_lin           # (k_lin, C)
            gb_lin = g.sum(axis=0)                      # (C,)

            # FM embeddings gradient: dL/dE = g_c * (S_fc - E_jvjfc)  summed over samples
            # For each sample, each class, each factor: grad = g[b,c] * (S[b,f,c] - E[j,v,f,c])
            # Vectorized: accumulate per (j, v, f, c)
            gE = np.zeros_like(E)
            for j in range(d):
                vals = xb[:, j]  # (B,)
                # g shape (B, C) -> (B, 1, C)
                # S shape (B, K, C)
                # For each factor f: grad[b, f, c] = g[b, c] * (S[b, f, c] - E[j, v_b, f, c])
                # We'll loop over factors for clarity (K=8 small)
                for f in range(K):
                    Sf = S[:, f, :]          # (B, C)
                    Ef = E[j, vals, f, :]    # (B, C)
                    grad_f = g[:, None, :] * (Sf[:, None, :] - Ef[:, None, :])  # (B, 1, C) * (B, C) -> (B, C)? Wait
                    # g is (B, C), Sf is (B, C), Ef is (B, C)
                    # grad_f[b, c] = g[b, c] * (Sf[b, c] - Ef[b, c])
                    grad_f = g * (Sf - Ef)     # (B, C)
                    # Accumulate into gE[j, vals, f, :]
                    np.add.at(gE[j, :, f, :], vals, grad_f)
            gE += L2_FM * E

            grads = [gW_lin, gb_lin, gE]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export linear tables in same per-byte format as label-linear
    # T_lin[j][v] = enc_lin[j][v] @ W_lin  -> (d, 256, C)
    T_lin = np.zeros((d, 256, C), np.float32)
    off = 0
    for j, E_enc in enumerate(enc_lin):
        w = E_enc.shape[1]
        T_lin[j] = (E_enc @ W_lin[off:off + w]).astype(np.float32)
        off += w

    # Flatten embeddings: (d, 256, K*C)
    E_flat = E.reshape(d, 256, K * C).astype(np.float32)

    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += T_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += E_flat.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: magic=0x464D31, int32 d, K, C; float32 T_lin[d][256][C], b_lin[C], E[d][256][K*C]. */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *b_lin = T_lin + (long)d * 256 * C;
    const float *E = b_lin + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * K * C);
    float *Q = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) scores[c] = b_lin[c];
        for (int j = 0; j < d; j++) {
            const float *t = T_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }

        // FM part: S_fc = sum_j E[j, x_j, f, c], Q_fc = sum_j E^2
        memset(S, 0, sizeof(float) * K * C);
        memset(Q, 0, sizeof(float) * K * C);
        for (int j = 0; j < d; j++) {
            const float *ej = E + ((long)j * 256 + xi[j]) * K * C;
            for (int fc = 0; fc < K * C; fc++) {
                float v = ej[fc];
                S[fc] += v;
                Q[fc] += v * v;
            }
        }
        for (int fc = 0; fc < K * C; fc++) {
            scores[fc % C] += 0.5f * (S[fc] * S[fc] - Q[fc]);
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```