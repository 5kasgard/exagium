```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 columns with 8 categorical → sparse one-hot features (14 non-zeros/sample). FM models pairwise interactions via low-rank embeddings (K=4), capturing critical crosses (education×occupation, marital×sex) that linear misses. Expect ~0.858 dev accuracy (beats label-linear 0.8524) at ~1500 Ir/item (2× linear, ⅓ mlp16). Failure: if interactions are negligible or optimization diverges, accuracy ≤ label-linear.
```
```python
import json, math, struct, sys
import numpy as np

K = 4
SEED, LR, L2, L2_V, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-4, 64, 600000, 100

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
    n_feat = d * 256

    rng = np.random.default_rng(SEED)
    w0 = np.zeros(C, np.float32)
    w = np.zeros((C, n_feat), np.float32)
    V = (rng.normal(0, 0.01, (C, n_feat, K)) * math.sqrt(1.0 / K)).astype(np.float32)

    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    t = 0
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    indices = np.arange(n)

    for epoch in range(n_epochs):
        rng.shuffle(indices)
        for s in range(0, n, BATCH):
            idx = indices[s:s+BATCH]
            if len(idx) == 0: continue
            Xb = X[idx]
            yb = y[idx]
            B = len(idx)

            feat_idx = Xb + np.arange(d) * 256

            lin_scores = w0 + np.sum(w[:, feat_idx], axis=2).T

            pair_scores = np.zeros((B, C), np.float32)
            for c in range(C):
                V_active = V[c][feat_idx]
                gram = V_active @ V_active.transpose(0, 2, 1)
                pair_scores[:, c] = np.sum(np.triu(gram, 1), axis=(1,2))

            scores = lin_scores + pair_scores
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad = probs / B

            grad_w0 = grad.sum(axis=0)

            grad_w = np.zeros_like(w)
            for c in range(C):
                np.add.at(grad_w[c], feat_idx, grad[:, c])

            grad_V = np.zeros_like(V)
            for c in range(C):
                Vc_active = V[c][feat_idx]
                sum_Vc = Vc_active.sum(axis=1)
                for b in range(B):
                    gc = grad[b, c]
                    if gc == 0: continue
                    for i in range(d):
                        fi = feat_idx[b, i]
                        grad_V[c, fi] += gc * (sum_Vc[b] - Vc_active[b, i])

            grad_w += L2 * w
            grad_V += L2_V * V

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0**2
            w0 -= LR * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w**2
            w -= LR * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V**2
            V -= LR * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)

    out = struct.pack("<4i", 0x464D3100, d, K, C)
    out += w0.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    int n_feat = d * 256;
    long expected = 16 + 4L * (C + C * n_feat + C * n_feat * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *w = p; p += C * n_feat;
    const float *V = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *V_active = malloc(sizeof(float) * C * d * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = w0[c];
            for (int j = 0; j < d; j++) {
                int fi = j * 256 + xi[j];
                scores[c] += w[c * n_feat + fi];
            }
        }

        for (int c = 0; c < C; c++) {
            for (int j = 0; j < d; j++) {
                int fi = j * 256 + xi[j];
                const float *v = V + c * n_feat * K + fi * K;
                for (int f = 0; f < K; f++)
                    V_active[c * d * K + j * K + f] = v[f];
            }
            for (int i2 = 0; i2 < d; i2++) {
                for (int j2 = i2 + 1; j2 < d; j2++) {
                    float dot = 0.0f;
                    for (int f = 0; f < K; f++)
                        dot += V_active[c * d * K + i2 * K + f] * V_active[c * d * K + j2 * K + f];
                    scores[c] += dot;
                }
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```