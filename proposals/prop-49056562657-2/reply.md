```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong feature interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. FM captures all pairwise interactions via K=8 embeddings per feature value, with O(d·K·C) inference. Trained with Adam on softmax loss, deterministic seed 1. Expected: dev accuracy > 0.8524 (label-linear) at < 2000 Ir/item. Fails if accuracy ≤ 0.8524 or cost ≥ 2000 Ir/item.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    n_feat = d * 256
    bias_idx = n_feat
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, (C, n_feat + 1)).astype(np.float32)
    V = rng.normal(0, 0.01, (C, n_feat, K)).astype(np.float32)

    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(idx)

            scores = np.zeros((B, C), np.float32)
            for c in range(C):
                lin = np.full(B, w[c, bias_idx], np.float32)
                for j in range(d):
                    fi = xb[:, j] + j * 256
                    lin += w[c, fi]
                inter = np.zeros(B, np.float32)
                for f in range(K):
                    sv = np.zeros(B, np.float32)
                    sv2 = np.zeros(B, np.float32)
                    for j in range(d):
                        fi = xb[:, j] + j * 256
                        v = V[c, fi, f]
                        sv += v
                        sv2 += v * v
                    inter += sv * sv - sv2
                scores[:, c] = lin + 0.5 * inter

            mx = scores.max(axis=1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / ex.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B

            gw = np.zeros_like(w)
            gV = np.zeros_like(V)
            for c in range(C):
                g = grad_scores[:, c]
                gw[c, bias_idx] += g.sum()
                for j in range(d):
                    fi = xb[:, j] + j * 256
                    np.add.at(gw[c], fi, g)
                for f in range(K):
                    sv = np.zeros(B, np.float32)
                    for j in range(d):
                        fi = xb[:, j] + j * 256
                        sv += V[c, fi, f]
                    for j in range(d):
                        fi = xb[:, j] + j * 256
                        dv = g * (sv - V[c, fi, f])
                        np.add.at(gV[c, :, f], fi, dv)

            gw += L2 * w
            gV += L2 * V

            t += 1
            for param, grad, m, v in [(w, gw, m_w, v_w), (V, gV, m_V, v_V)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    out = struct.pack("<4i", 0x464D3130, d, K, C)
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
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int n_feat = d * 256;
    long expected = 16 + 4L * ((long)C * (n_feat + 1) + (long)C * n_feat * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w = (const float *)(hd + 4);
    const float *V = w + (long)C * (n_feat + 1);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = w[(long)c * (n_feat + 1) + n_feat];
            for (int j = 0; j < d; j++) {
                int idx = j * 256 + xi[j];
                scores[c] += w[(long)c * (n_feat + 1) + idx];
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }
            for (int j = 0; j < d; j++) {
                int idx = j * 256 + xi[j];
                for (int f = 0; f < K; f++) {
                    float v = V[((long)c * n_feat + idx) * K + f];
                    sum_v[f] += v;
                    sum_v2[f] += v * v;
                }
            }
            for (int f = 0; f < K; f++) inter += sum_v[f] * sum_v[f] - sum_v2[f];
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```