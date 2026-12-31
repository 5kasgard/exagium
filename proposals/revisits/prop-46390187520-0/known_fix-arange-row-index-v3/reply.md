```hypothesis
Factorization Machine (degree-2, rank 4) captures pairwise feature interactions (e.g., education×occupation, capital-gain×hours) that are known to matter for Adult income prediction. It adds only 4×d×256 extra floats over linear and evaluates in O(k·d) with a single fused loop, so inference should stay close to label-linear speed. If dev accuracy does not exceed label-linear by ≥0.002 or instruction cost exceeds 2× label-linear, the hypothesis fails.
```

```python
"""Factorization Machine (degree 2, rank k) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored per byte, categorical one-hot over training values (255=unseen).
Exports: magic 0x464D3231, d, k, C; float32 w0, W[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 4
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
    rng = np.random.default_rng(SEED)

    # Build per-column encoding: for ordinal, z-score per byte value; for categorical, one-hot over observed values.
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256, 1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E.astype(np.float32))  # (256, nvals)

    # We will train on the concatenated feature space but keep per-column factor matrices.
    # Let W_lin[j][byte] be the linear weight for column j, byte value.
    # Let V[j][byte][f] be the factor vector (k-dim) for column j, byte value.
    # Since enc[j] maps byte -> feature vector, we can think of W_lin[j][byte] = w_col[j] @ enc[j][byte]
    # but it's simpler to learn per-byte linear weight directly (256 per column) and per-byte factor vector.
    # Initialize
    w0 = np.float32(0.0)
    W_lin = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward: compute logit for each example
            # logit = w0 + sum_j W_lin[j, xb[:,j]] + sum_f ( (sum_j V[j, xb[:,j], f])^2 - sum_j V[j, xb[:,j], f]^2 ) / 2
            lin = w0 + np.sum(W_lin[np.arange(d), xb.T], axis=0)  # (B,)
            # factor part
            # sum_j V[j, x, f] for each f
            sumV = np.zeros((B, K), dtype=np.float32)
            sumV2 = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vj = V[j, xb[:, j]]  # (B, K)
                sumV += vj
                sumV2 += vj * vj
            fm = 0.5 * np.sum(sumV * sumV - sumV2, axis=1)  # (B,)
            logit = lin + fm  # (B,)

            # Logistic loss gradient wrt logit
            # For binary C=2, we use sigmoid; for multi-class we'd use softmax.
            # Here C=2, so target is 0/1. Use sigmoid cross-entropy.
            # p = 1/(1+exp(-logit)), grad = p - y
            p = 1.0 / (1.0 + np.exp(-logit))
            g = (p - yb).astype(np.float32)  # (B,)

            # Gradients
            # w0
            gw0 = g.mean()
            # W_lin
            gW = np.zeros_like(W_lin)
            for j in range(d):
                np.add.at(gW[j], xb[:, j], g)
            gW /= B
            gW += L2 * W_lin
            # V
            gV = np.zeros_like(V)
            for j in range(d):
                vj = V[j, xb[:, j]]  # (B, K)
                sumV_j = sumV  # already computed per example
                # d(fm)/dV[j, x, f] = g * (sumV[f] - V[j, x, f])
                # So for each example, each f: g[i] * (sumV[i,f] - vj[i,f])
                for f in range(K):
                    grad = g * (sumV[:, f] - vj[:, f])
                    np.add.at(gV[j, :, f], xb[:, j], grad)
            gV /= B
            gV += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (gw0 * gw0)
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # W_lin
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * (gW * gW)
            W_lin -= LR * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * (gV * gV)
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Export weights
    # Layout: magic, d, K, C; w0; W_lin[d][256]; V[d][256][K]
    magic = 0x464D3231  # "FM21"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2, rank k) inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (0 or 1 for binary). */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 16 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // expected size: 16 + 4*(1 + d*256 + d*256*K)
    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + K));
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W = p + 1;                     // [d][256]
    const float *V = p + 1 + (long)d * 256;     // [d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = malloc(sizeof(float) * K);
    float *sumV2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        for (int f = 0; f < K; f++) { sumV[f] = 0.0f; sumV2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *wj = W + (long)j * 256;
            const float *vj = V + ((long)j * 256 + v) * K;
            logit += wj[v];
            for (int f = 0; f < K; f++) {
                float val = vj[f];
                sumV[f] += val;
                sumV2[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            logit += 0.5f * (sumV[f] * sumV[f] - sumV2[f]);
        }

        // Binary classification: sigmoid(logit) > 0.5 <=> logit > 0
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```