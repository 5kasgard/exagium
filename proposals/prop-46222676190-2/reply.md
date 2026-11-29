```hypothesis
Family: label-fm (Factorization Machine). Each (position, byte) pair gets a per-class linear weight and a shared low-rank embedding (K=4). The score adds linear terms plus pairwise dot products of embeddings across all 16 positions, capturing n-gram interactions crucial for character prediction. Trained with Adam on cross-entropy. Beats label-linear by modeling position interactions; fails if K=4 is too small or training overfits (dev accuracy <= 0.34).
```

```python
import json, math, struct, sys
import numpy as np

K = 4
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
MAX_EPOCHS = 20
SAMPLES = 600000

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
    V = 256
    rng = np.random.default_rng(SEED)

    bias = np.zeros(C, np.float32)
    W_lin = rng.normal(0, 0.01, (C, d * V)).astype(np.float32)
    V_emb = rng.normal(0, 0.01, (C, d * V, K)).astype(np.float32)

    params = [bias, W_lin, V_emb]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            scores = bias[None, :].copy()
            for f in range(d):
                idxs = f * 256 + xb[:, f]
                scores += W_lin[:, idxs].T

            sum_v = np.zeros((B, C, K), np.float32)
            sum_sq_v = np.zeros((B, C, K), np.float32)
            for f in range(d):
                idxs = f * 256 + xb[:, f]
                v = V_emb[:, idxs, :].transpose(1, 0, 2)
                sum_v += v
                sum_sq_v += v * v
            pairwise = 0.5 * np.sum(sum_v * sum_v - sum_sq_v, axis=2)
            scores += pairwise

            max_s = np.max(scores, axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            grad = probs
            grad[np.arange(B), yb] -= 1.0
            grad /= B

            g_bias = np.sum(grad, axis=0)
            g_W_lin = np.zeros_like(W_lin)
            g_V_emb = np.zeros_like(V_emb)

            for f in range(d):
                idxs = f * 256 + xb[:, f]
                np.add.at(g_W_lin, (np.arange(C)[:, None], idxs[None, :]), grad.T)
                v_f = V_emb[:, idxs, :].transpose(1, 0, 2)
                diff = (sum_v - v_f) * grad[:, :, None]
                np.add.at(g_V_emb, (np.arange(C)[:, None], idxs[None, :], slice(None)), diff.transpose(1, 0, 2))

            g_bias += L2 * bias
            g_W_lin += L2 * W_lin
            g_V_emb += L2 * V_emb

            t += 1
            grads = [g_bias, g_W_lin, g_V_emb]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V_emb.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (C + C * d * 256 + C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W_lin = bias + C;
    const float *V_emb = W_lin + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *sum_v = malloc(C * K * sizeof(float));
    float *sum_sq_v = malloc(C * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                sum_v[c*K + kk] = 0.0f;
                sum_sq_v[c*K + kk] = 0.0f;
            }
        }

        for (int f = 0; f < d; f++) {
            unsigned char v = xi[f];
            int idx = f * 256 + v;
            for (int c = 0; c < C; c++) {
                scores[c] += W_lin[c * (d*256) + idx];
                const float *V_ptr = V_emb + (long)c * d * 256 * K + (long)idx * K;
                for (int kk = 0; kk < K; kk++) {
                    float v_emb = V_ptr[kk];
                    sum_v[c*K + kk] += v_emb;
                    sum_sq_v[c*K + kk] += v_emb * v_emb;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float pairwise = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_v[c*K + kk];
                float ssq = sum_sq_v[c*K + kk];
                pairwise += 0.5f * (sv * sv - ssq);
            }
            scores[c] += pairwise;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(scores);
    free(sum_v);
    free(sum_sq_v);
    return 0;
}
```