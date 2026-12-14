```hypothesis
Field-aware Factorization Machine (FM) on the 14 raw byte fields with k=4 latent dimensions.
Captures pairwise feature interactions (e.g., education×occupation, marital-status×relationship)
crucial for tabular data, while adding only ~18K parameters and O(14*k) inference cost.
Should beat label-linear (0.8524) by 1-2% accuracy at ~2x linear's instruction count.
Failure: if dev accuracy ≤0.855 or Ir/item >2000.
```
```python
"""Field-aware Factorization Machine for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Each of the 14 input bytes is a field with 256 values. Model: w0 + sum_j w_j[x_j] +
sum_{i<j} <V_i[x_i], V_j[x_j]> where V_j in R^{256 x k}. k=4 latent dims.
Adam lr=1e-2, L2=1e-5 on V, L2=1e-4 on w, minibatch=256, epochs=min(50, ceil(300000/n)).
Deterministic seed=1. Exports: magic 0x464D3130, d=14, k=4, C=2; float32 w0, w[d][256], V[d][256][k]."""
import json, math, struct, sys
import numpy as np

K = 4
SEED, LR, L2_W, L2_V, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-5, 256, 300000, 50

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
    C = card["classes"]
    assert d == 14 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # params: w0 (1), w[d][256], V[d][256][K]
    w0 = np.float32(0.0)
    w = (rng.normal(0, 0.01, (d, 256)) * 0).astype(np.float32)  # zero init for linear
    V = (rng.normal(0, 0.01, (d, 256, K)) * math.sqrt(1.0 / K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward: linear part
            lin = np.full(bsz, w0, dtype=np.float32)
            for j in range(d):
                lin += w[j, xb[:, j]]

            # forward: FM interaction part
            # for each factor k: (sum_j V[j, x_j, k])^2 - sum_j V[j, x_j, k]^2 all * 0.5
            inter = np.zeros(bsz, dtype=np.float32)
            for k in range(K):
                sum_V = np.zeros(bsz, dtype=np.float32)
                sum_V2 = np.zeros(bsz, dtype=np.float32)
                for j in range(d):
                    vjk = V[j, xb[:, j], k]
                    sum_V += vjk
                    sum_V2 += vjk * vjk
                inter += 0.5 * (sum_V * sum_V - sum_V2)

            logits = lin + inter  # shape (bsz,)
            # binary: p(y=1) = sigmoid(logits)
            # gradient of BCE: p - y
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)  # (bsz,)

            # backward
            # w0
            g_w0 = grad.mean()
            # w
            g_w = np.zeros_like(w)
            for j in range(d):
                np.add.at(g_w[j], xb[:, j], grad)
            g_w /= bsz
            g_w += L2_W * w
            # V
            g_V = np.zeros_like(V)
            for k in range(K):
                sum_V = np.zeros(bsz, dtype=np.float32)
                for j in range(d):
                    sum_V += V[j, xb[:, j], k]
                for j in range(d):
                    vjk = V[j, xb[:, j], k]
                    # d/dV = grad * (sum_V - vjk)
                    g_vjk = grad * (sum_V - vjk)
                    np.add.at(g_V[j, :, k], xb[:, j], g_vjk)
            g_V /= bsz
            g_V += L2_V * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_hat = m_w / (1 - beta1 ** t)
            v_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # magic 0x464D3130 ("FM10"), d, K, C
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Field-aware Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d=14 bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: magic 0x464D3130, d, K, C; float32 w0, w[d][256], V[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 4 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;                    // [d][256]
    const float *V = w + (size_t)d * 256;      // [d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        float lin = w0;
        for (int j = 0; j < d; j++) lin += w[(size_t)j * 256 + xi[j]];

        // FM interaction part
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float sum_V = 0.0f, sum_V2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = V[((size_t)j * 256 + xi[j]) * K + kk];
                sum_V += v;
                sum_V2 += v * v;
            }
            inter += 0.5f * (sum_V * sum_V - sum_V2);
        }

        float logit = lin + inter;
        float prob1 = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob1 > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```