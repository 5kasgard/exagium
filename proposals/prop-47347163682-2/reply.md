```hypothesis
Propose label-fm: a degree-2 factorization machine with embedding size k=4.
Each of the 14 byte features gets a scalar linear weight and a k-d embedding per value (256 values).
Logit = bias + Σ linear[j, x_j] + ½( (Σ emb[j, x_j])² - Σ emb[j, x_j]² ).
Interactions capture combinatorial effects (e.g., education × occupation) that linear models miss.
Parameters: 1 + 14·256 + 14·256·4 = 17,921 floats (tiny). Inference: O(d·k) = 56 FMA per item, similar speed to label-linear.
If dev accuracy ≤ 0.8524 (label-linear), the interaction terms do not help for this task.
```
```python
"""Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: int32 magic 0x464D5F31, d, k, 1; float32 bias, linear[d][256], emb[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    n = X.shape[0]

    # split: first 80% train, last 20% validation (by file order)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(Xb):
        """Xb: (B, d) uint8 -> logits (B,)"""
        B = Xb.shape[0]
        lin_sum = np.zeros(B, np.float32)
        emb_sum = np.zeros((B, K), np.float32)
        emb_sq_sum = np.zeros((B, K), np.float32)
        for j in range(d):
            xj = Xb[:, j]
            lin_sum += linear[j, xj]
            ej = emb[j, xj]          # (B, K)
            emb_sum += ej
            emb_sq_sum += ej * ej
        inter = 0.5 * np.sum(emb_sum * emb_sum - emb_sq_sum, axis=1)
        return bias + lin_sum + inter

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            B = len(yb)

            # forward
            lin_sum = np.zeros(B, np.float32)
            emb_sum = np.zeros((B, K), np.float32)
            emb_sq_sum = np.zeros((B, K), np.float32)
            for j in range(d):
                xj = Xb[:, j]
                lin_sum += linear[j, xj]
                ej = emb[j, xj]
                emb_sum += ej
                emb_sq_sum += ej * ej
            inter = 0.5 * np.sum(emb_sum * emb_sum - emb_sq_sum, axis=1)
            logits = bias + lin_sum + inter
            p = sigmoid(logits)

            # gradients
            grad_logits = (p - yb).astype(np.float32)  # (B,)
            g_bias = grad_logits.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)
            for j in range(d):
                xj = Xb[:, j]
                # linear gradient
                for v in range(256):
                    mask = (xj == v)
                    if mask.any():
                        g_lin[j, v] = grad_logits[mask].mean()
                # embedding gradient
                # d(inter)/d(emb[j, xj, u]) = emb_sum[u] - ej[u]
                # grad_emb = grad_logits * (emb_sum - ej)
                ej = emb[j, xj]  # (B, K)
                diff = emb_sum - ej
                for u in range(K):
                    for v in range(256):
                        mask = (xj == v)
                        if mask.any():
                            g_emb[j, v, u] = (grad_logits[mask] * diff[mask, u]).mean()
            # L2
            g_lin += L2 * linear
            g_emb += L2 * emb

            t += 1
            # Adam updates
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)

            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            emb -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

    # write weights
    magic = 0x464D5F31  # "FM_1"
    out = struct.pack("<4i", magic, d, K, 1)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree 2) inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output one byte (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1) { fprintf(stderr, "expected C=1\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = 0.0f;
        float emb_sum[16];  // K <= 16
        float emb_sq_sum[16];
        for (int u = 0; u < K; u++) { emb_sum[u] = 0.0f; emb_sq_sum[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin_sum += linear[(long)j * 256 + v];
            const float *ej = emb + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float e = ej[u];
                emb_sum[u] += e;
                emb_sq_sum[u] += e * e;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += emb_sum[u] * emb_sum[u] - emb_sq_sum[u];
        inter *= 0.5f;
        float logit = bias + lin_sum + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```