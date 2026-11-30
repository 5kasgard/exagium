```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 mixed ordinal/categorical bytes; FMs capture pairwise interactions via low-rank embeddings, which are known to excel on such tabular data. With K=8 embeddings per feature-value, the model has ~65k parameters (vs. ~18k for label-linear) but inference stays cheap: 2 classes × (14×K mul-add + K²) ≈ 500 FLOPs/item. Expect dev accuracy >0.855 (beating label-linear's 0.8524) at similar latency. If dev accuracy ≤0.8524, the extra parameters do not pay off.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-scored scalar per byte; categorical -> one-hot per byte.
Model: per-class bias, linear weight, and K-dim embedding for each (feature, byte).
Loss: softmax cross-entropy. Optimizer: Adam (lr=3e-3, L2=1e-4, batch=64).
Epochs: min(100, ceil(600000 / n)). Exported as flat float32 tables."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464D4C31  # 'FML1'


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    bias = np.zeros(C, np.float32)
    emb = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)
    lin = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_lin, v_lin = np.zeros_like(lin), np.zeros_like(lin)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            b = xb.shape[0]

            # Forward
            logits = bias[None, :].astype(np.float32)  # (1, C)
            sum_emb = np.zeros((b, C, K), np.float32)
            for j in range(d):
                v = xb[:, j]
                for c in range(C):
                    logits[:, c] += lin[c, j, v]
                    sum_emb[:, c, :] += emb[c, j, v, :]

            sum_emb_sq = sum_emb ** 2
            interaction = 0.5 * np.sum(sum_emb**2 - sum_emb_sq, axis=2)  # (b, C)
            logits += interaction

            # Softmax + cross-entropy gradient
            max_logit = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            dlogits = probs / b
            dlogits[np.arange(b), yb] -= 1.0 / b

            # Backward
            dbias = np.sum(dlogits, axis=0)
            grad_lin = np.zeros_like(lin)
            grad_emb = np.zeros_like(emb)

            for c in range(C):
                dc = dlogits[:, c]  # (b,)
                for j in range(d):
                    v = xb[:, j]
                    # linear gradient
                    np.add.at(grad_lin[c, j], v, dc)
                    # embedding gradient
                    s_f = sum_emb[:, c, :]  # (b, K)
                    for f in range(K):
                        emb_val = emb[c, j, v, f]
                        grad_emb_f = (s_f[:, f] - emb_val) * dc
                        np.add.at(grad_emb[c, j, :, f], v, grad_emb_f)

            # L2 regularization
            dbias += L2 * bias
            grad_lin += L2 * lin
            grad_emb += L2 * emb

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * dbias * dbias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # lin
            m_lin = beta1 * m_lin + (1 - beta1) * grad_lin
            v_lin = beta2 * v_lin + (1 - beta2) * grad_lin * grad_lin
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            lin -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * grad_emb
            v_emb = beta2 * v_emb + (1 - beta2) * grad_emb * grad_emb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, K, C; bias[C]; then for each class, feature, value: emb[K], lin[1]
    total_floats = C + C * d * 256 * (K + 1)
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += bias.astype("<f4").tobytes()
    for c in range(C):
        for j in range(d):
            for v in range(256):
                out += emb[c, j, v].astype("<f4").tobytes()
                out += struct.pack("<f", lin[c, j, v])
    if len(out) != 16 + 4 * total_floats:
        raise RuntimeError("Weight size mismatch")
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (argmax logit).
 * Weights: magic(0x464D4C31), d, K, C (int32); bias[C] (float32);
 * then for each class c, feature j, value v: emb[K] (float32), lin (float32).
 * Inference: logit_c = bias_c + sum_j lin_{c,j,v_j} + 0.5*sum_f((sum_j emb_{c,j,v_j,f})^2 - sum_j emb_{c,j,v_j,f}^2) */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expected_floats = C + (long)C * d * 256 * (K + 1);
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *params = bias + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *logits = malloc(C * sizeof(float));
    float *sum_emb = malloc(C * K * sizeof(float));
    float *sum_emb_sq = malloc(C * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            logits[c] = bias[c];
            for (int f = 0; f < K; f++) {
                sum_emb[c * K + f] = 0.0f;
                sum_emb_sq[c * K + f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                long base = ((long)c * d + j) * 256 + v;
                const float *p = params + base * (K + 1);
                logits[c] += p[K];  // linear weight
                for (int f = 0; f < K; f++) {
                    float e = p[f];
                    sum_emb[c * K + f] += e;
                    sum_emb_sq[c * K + f] += e * e;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = sum_emb[c * K + f];
                inter += s * s - sum_emb_sq[c * K + f];
            }
            logits[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```