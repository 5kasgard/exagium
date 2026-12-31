```hypothesis
Family: label-fm (Factorization Machine for binary classification).
Why: Adult has strong feature interactions (education×occupation, marital-status×sex, age×hours-per-week) that linear models miss. FM captures all pairwise interactions via low-rank factorization in O(d·k) time (d=14, k=8), adding only ~130 KB weights. It should beat label-linear (0.8524) on accuracy while staying near 1000 Ir/item.
Failure signal: Dev accuracy ≤ 0.8524 or Ir/item > 2000 means interactions aren't helping or cost too much.
```
```python
"""Factorization Machine for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread. FM: logit = w0 + Σ W[j][x_j] + 0.5*(||Σ V[j][x_j]||^2 - Σ ||V[j][x_j]||^2).
Adam lr=1e-2, L2=1e-4, batch=256, epochs=30. Exports: magic, d, k, C=2, w0, W[d][256], V[d][256][k] (float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-2, 1e-4, 256, 30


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    w0 = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward: compute logits for batch
            # Linear part
            lin = w0 + np.sum(W[np.arange(d), xb.T], axis=0)  # (b,)
            # Interaction part via FM trick
            # Sum embeddings: S[b, K] = Σ_j V[j, xb[:,j], :]
            S = np.zeros((b, K), dtype=np.float32)
            SQ = np.zeros(b, dtype=np.float32)
            for j in range(d):
                vj = V[j, xb[:, j], :]          # (b, K)
                S += vj
                SQ += np.sum(vj * vj, axis=1)
            inter = 0.5 * (np.sum(S * S, axis=1) - SQ)  # (b,)
            logit = lin + inter                    # (b,)

            # Logistic loss gradient: ∂L/∂logit = sigmoid(logit) - y
            p = 1.0 / (1.0 + np.exp(-logit))       # (b,)
            grad_logit = (p - yb).astype(np.float32)  # (b,)

            # Gradients
            # w0
            gw0 = float(np.mean(grad_logit))
            # W: for each j, scatter-add grad_logit to W[j, xb[:,j]]
            gW = np.zeros_like(W)
            for j in range(d):
                np.add.at(gW[j], xb[:, j], grad_logit)
            gW /= b
            gW += L2 * W
            # V: ∂inter/∂V[j, x_j, f] = S[f] - V[j, x_j, f]
            gV = np.zeros_like(V)
            for j in range(d):
                vj = V[j, xb[:, j], :]              # (b, K)
                # grad for active embeddings: (S - vj) * grad_logit[:,None]
                gvj = (S - vj) * grad_logit[:, None]  # (b, K)
                np.add.at(gV[j], xb[:, j], gvj)
            gV /= b
            gV += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            # W
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Pack weights: magic, d, K, C, w0, W[d][256], V[d][256][K]
    magic = 0x464D0001  # "FM\0\x01"
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for binary label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0 or 1).
 * Weights format: int32 magic(0x464D0001), d, K, C; float w0; float W[d][256]; float V[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        /* Linear part */
        for (int j = 0; j < d; j++) logit += W[(long)j * 256 + xi[j]];

        /* FM interaction: 0.5 * (||sum V_j||^2 - sum ||V_j||^2) */
        memset(S, 0, sizeof(float) * K);
        float SQ = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *vj = V + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float val = vj[f];
                S[f] += val;
                SQ += val * val;
            }
        }
        float SS = 0.0f;
        for (int f = 0; f < K; f++) SS += S[f] * S[f];
        logit += 0.5f * (SS - SQ);

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    free(S);
    return 0;
}
```