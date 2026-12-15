```hypothesis
Factorization machines capture pairwise feature interactions via low-rank embeddings, which are known to be effective on tabular data like Adult where combinations of categorical features (e.g., education × occupation) are predictive. This model adds only O(K·d·256) parameters and inference cost O(K·d) per item, staying close to label-linear's speed. If dev accuracy does not exceed label-linear (0.8524) or instruction cost exceeds label-mlp16 (~2300 Ir/item), the approach fails its goal.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters chosen on the tuning split (last 20% of train.in)
SEED = 1
LR = 0.01
BATCH = 256
EPOCHS = 10
K = 4                 # factorization rank
L2 = 1e-5             # L2 regularization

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
    n, d = X.shape
    y_bin = 2 * y - 1                     # 0 -> -1, 1 -> 1
    total_features = d * 256
    rng = np.random.default_rng(SEED)

    w0 = np.float32(0.0)
    w = np.zeros(total_features, dtype=np.float32)
    V = (rng.normal(0, 0.01, size=(total_features, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]                   # (B, d)
            yb = y_bin[idx]               # (B,)
            B = len(idx)

            feat_indices = xb + np.arange(d) * 256   # (B, d)

            # Forward
            linear = w0 + np.sum(w[feat_indices], axis=1)
            V_feat = V[feat_indices]                  # (B, d, K)
            sum_V = np.sum(V_feat, axis=1)            # (B, K)
            sum_V2 = np.sum(V_feat ** 2, axis=1)      # (B, K)
            interaction = 0.5 * np.sum(sum_V ** 2 - sum_V2, axis=1)
            score = linear + interaction

            # Logistic loss gradient
            z = yb * score
            sig = 1.0 / (1.0 + np.exp(z))
            grad_score = - yb * sig                   # (B,)

            # Gradients
            g_w0 = np.mean(grad_score)
            g_w = np.zeros_like(w)
            np.add.at(g_w, feat_indices.ravel(), np.repeat(grad_score, d))
            g_w /= B

            g_V = np.zeros_like(V)
            for j in range(d):
                feat_j = feat_indices[:, j]
                V_j = V_feat[:, j, :]
                grad_V_j = grad_score[:, None] * (sum_V - V_j)
                np.add.at(g_V, feat_j, grad_V_j)
            g_V /= B

            # L2
            g_w += L2 * w
            g_V += L2 * V

            # Adam update
            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Write weights: magic, d, K, total_features, w0, w[total_features], V[total_features*K]
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, total_features)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];
    int K = hd[2];
    int total_features = hd[3];
    if (d != 14 || total_features != d * 256 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * total_features + 4L * total_features * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *ptr = (float *)(wb + 16);
    float w0 = *ptr++;
    float *w = ptr; ptr += total_features;
    float *V = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = w0;
        float sum_V[16] = {0};
        float sum_V2[16] = {0};
        for (int j = 0; j < d; j++) {
            int feat = j * 256 + xi[j];
            linear += w[feat];
            float *V_feat = V + (long)feat * K;
            for (int f = 0; f < K; f++) {
                float v = V_feat[f];
                sum_V[f] += v;
                sum_V2[f] += v * v;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < K; f++) interaction += sum_V[f] * sum_V[f] - sum_V2[f];
        interaction *= 0.5f;
        float score = linear + interaction;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```