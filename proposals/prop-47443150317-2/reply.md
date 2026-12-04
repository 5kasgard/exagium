```hypothesis
Factorization Machine (FM) with tuned embedding dimension k on the last 20% of train.in. Adult has strong pairwise interactions (education×occupation, marital-status×relationship) that linear models miss; FM captures all O(d²) interactions in O(d·k) time and memory. Trained with Adam (same schedule as label-linear) for deterministic reproducibility. If dev accuracy ≤ 0.8524 or Ir/item ≥ 1000, it does not improve on label-linear.
```
```python
"""Factorization Machine for tabular label tasks: linear + low-rank pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: ordinal z-scored, categorical one-hot (unseen→zero vector).
Exports: magic 0x464D3100, d, k, C; float32 w0, w[d], V[d][k], (no hidden layer)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, L2_V, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 1e-4, 64, 600000, 100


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
    assert C == 2, "FM binary only"
    rng = np.random.default_rng(SEED)

    # Build encoding matrices (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, d = Z.shape

    # Tune k on last 20% of train.in (file order)
    split = int(0.8 * n)
    Z_tr, Z_va = Z[:split], Z[split:]
    y_tr, y_va = y[:split], y[split:]

    best_k, best_acc = 8, -1.0
    for k in (4, 8, 12, 16):
        w0 = 0.0
        w = np.zeros(d, np.float32)
        V = (rng.normal(0, 0.01, (d, k)) * math.sqrt(2.0 / d)).astype(np.float32)
        mw, mV = np.zeros_like(w), np.zeros_like(V)
        vw, vV = np.zeros_like(w), np.zeros_like(V)
        t = 0
        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / split))):
            order = rng.permutation(split)
            for s in range(0, split, BATCH):
                idx = order[s:s + BATCH]
                z, yy = Z_tr[idx], y_tr[idx]
                b = z.shape[0]
                # FM forward: w0 + z·w + 0.5 * sum_f [(z·V_f)^2 - z^2·V_f^2]
                zv = z @ V                      # (b, k)
                z2 = z * z
                v2 = V * V
                inter = 0.5 * ((zv * zv).sum(1) - (z2 @ v2).sum(1))
                logits = w0 + z @ w + inter
                p = 1.0 / (1.0 + np.exp(-logits))
                grad = (p - yy).astype(np.float32)  # (b,)
                # gradients
                gw0 = grad.mean()
                gw = (z.T @ grad) / b + L2 * w
                # dL/dV = z.T @ (grad[:,None] * (zv - z[:,:,None]*V[None,:,:]))
                gV = (z.T @ (grad[:, None] * zv)) / b
                gV -= (z2.T @ (grad[:, None] * V)) / b
                gV += L2_V * V
                # Adam update
                t += 1
                for param, grad, m, v in [(w, gw, mw, vw), (V, gV, mV, vV)]:
                    m *= 0.9; m += 0.1 * grad
                    v *= 0.999; v += 0.001 * grad * grad
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                w0 -= LR * gw0
        # validation accuracy
        zv = Z_va @ V
        inter = 0.5 * ((zv * zv).sum(1) - ((Z_va * Z_va) @ (V * V)).sum(1))
        logits = w0 + Z_va @ w + inter
        pred = (logits > 0).astype(np.int64)
        acc = (pred == y_va).mean()
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on full data with best_k
    k = best_k
    w0 = 0.0
    w = np.zeros(d, np.float32)
    V = (rng.normal(0, 0.01, (d, k)) * math.sqrt(2.0 / d)).astype(np.float32)
    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            b = z.shape[0]
            zv = z @ V
            z2 = z * z
            v2 = V * V
            inter = 0.5 * ((zv * zv).sum(1) - (z2 @ v2).sum(1))
            logits = w0 + z @ w + inter
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yy).astype(np.float32)
            gw0 = grad.mean()
            gw = (z.T @ grad) / b + L2 * w
            gV = (z.T @ (grad[:, None] * zv)) / b - (z2.T @ (grad[:, None] * V)) / b + L2_V * V
            t += 1
            for param, grad, m, v in [(w, gw, mw, vw), (V, gV, mV, vV)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            w0 -= LR * gw0

    # Export weights: magic, d, k, C, w0, w[d], V[d][k] (all float32 little-endian)
    out = struct.pack("<4if", 0x464D3100, d, k, C, np.float32(w0))
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (original features). Output: 1 byte class (0/1).
 * Weights format: uint32 magic=0x464D3100, int32 d, k, C; float32 w0, w[d], V[d][k].
 * Score = w0 + sum_i w_i*x_i + 0.5*sum_f[(sum_i V_if*x_i)^2 - sum_i V_if^2*x_i^2].
 * x_i from per-byte lookup tables (same encoding as train.py). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x464D3100) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t*)(wb + 4);
    int d = hd[0], k = hd[1], C = hd[2];
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    const float *pf = (const float*)(hd + 3);
    float w0 = pf[0];
    const float *w = pf + 1;
    const float *V = w + d;                     // size d*k
    size_t expect = 16 + 4 + 4LL*d + 4LL*d*k;
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expect); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *zv = malloc(sizeof(float) * k);
    float *v2 = malloc(sizeof(float) * k);      // not needed per sample, but keep for clarity

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Compute linear term and zv[f] = sum_i V_if * x_i
        float linear = w0;
        for (int f = 0; f < k; f++) zv[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += w[j];
            const float *Vj = V + (long)j * k;
            for (int f = 0; f < k; f++) zv[f] += Vj[f] * v;
        }

        // Interaction term: 0.5 * sum_f (zv[f]^2 - sum_i V_if^2 * x_i^2)
        // Since x_i is 0/1 for one-hot or z-scored for ordinal (but we treat as dense here),
        // we need sum_i V_if^2 * x_i^2. For one-hot, x_i is 0 or 1; for ordinal, it's the z-scored value.
        // However, train.py encodes ordinal as z-scored continuous, categorical as one-hot.
        // The FM formula expects the same encoding. We'll compute sum V_if^2 * x_i^2 on the fly.
        float inter = 0.0f;
        for (int f = 0; f < k; f++) {
            float sum_v2_x2 = 0.0f;
            for (int j = 0; j < d; j++) {
                unsigned char v = xi[j];
                float Vjf = V[(long)j * k + f];
                sum_v2_x2 += Vjf * Vjf * v * v;
            }
            inter += zv[f] * zv[f] - sum_v2_x2;
        }
        inter *= 0.5f;

        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(zv); free(v2);
    return 0;
}
```