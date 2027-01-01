```hypothesis
Family: label-fm (Factorization Machine). The anomaly types (spike, level shift, frequency change) manifest as pairwise interactions between time steps in a sinusoid: phase coherence for frequency, local deviation context for spikes, sustained offset for level shifts. A degree-2 FM captures these interactions via learned embeddings per (position, byte-value) with O(d·K) inference (K=4) using the FM trick, adding only ~400 FLOPs/item over label-linear. If dev accuracy does not beat label-linear, the anomalies are sufficiently characterized by per-timestep marginals (mean, max) alone.
```
```python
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


def softmax_ce_grad(logits, y):
    max_logit = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logit)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_epoch(X, y, params, state, t, rng, n, d, C):
    T, E, W_fm, bias = params
    m, v = state
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s + BATCH]
        xb, yb = X[idx], y[idx]
        B = len(yb)

        lin = bias.copy()
        for j in range(d):
            lin += T[j, xb[:, j], :]

        sum_emb = np.zeros((B, K), np.float32)
        sum_sq_emb = np.zeros((B, K), np.float32)
        for j in range(d):
            ej = E[j, xb[:, j], :]
            sum_emb += ej
            sum_sq_emb += ej * ej
        inter = 0.5 * (sum_emb * sum_emb - sum_sq_emb)
        scores = lin + inter @ W_fm

        g = softmax_ce_grad(scores, yb)

        g_bias = g.sum(axis=0)
        g_W_fm = inter.T @ g
        g_inter = g @ W_fm.T

        g_E = np.zeros_like(E)
        g_T = np.zeros_like(T)
        for j in range(d):
            ej = E[j, xb[:, j], :]
            g_E[j, xb[:, j], :] += g_inter * (sum_emb - ej)
            g_T[j, xb[:, j], :] += g

        g_T += L2 * T
        g_E += L2 * E
        g_W_fm += L2 * W_fm

        grads = [g_T, g_E, g_W_fm, g_bias]
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * gr
            v[i] = 0.999 * v[i] + 0.001 * gr * gr
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return t


def eval_acc(X, y, params, d, C):
    T, E, W_fm, bias = params
    n = X.shape[0]
    lin = np.tile(bias, (n, 1))
    for j in range(d):
        lin += T[j, X[:, j], :]
    sum_emb = np.zeros((n, K), np.float32)
    sum_sq_emb = np.zeros((n, K), np.float32)
    for j in range(d):
        ej = E[j, X[:, j], :]
        sum_emb += ej
        sum_sq_emb += ej * ej
    inter = 0.5 * (sum_emb * sum_emb - sum_sq_emb)
    scores = lin + inter @ W_fm
    return (scores.argmax(axis=1) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d = card["classes"], card["input"]["bytes"]
    n = X.shape[0]

    tune = int(0.8 * n)
    X_tr, y_tr = X[:tune], y[:tune]
    X_va, y_va = X[tune:], y[tune:]

    rng = np.random.default_rng(SEED)
    T = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    E = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    W_fm = rng.normal(0, 0.01, (K, C)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [T, E, W_fm, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_acc, best_params, t = -1, None, 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))):
        t = train_epoch(X_tr, y_tr, params, state, t, rng, len(X_tr), d, C)
        acc = eval_acc(X_va, y_va, params, d, C)
        if acc > best_acc:
            best_acc, best_params = acc, [p.copy() for p in params]

    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        t = train_epoch(X, y, params, state, t, rng, n, d, C)

    T, E, W_fm, bias = params
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += T.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    out += W_fm.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }

    long expected = 16;
    expected += 4L * d * 256 * C;
    expected += 4L * d * 256 * K;
    expected += 4L * K * C;
    expected += 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *T = p; p += d * 256 * C;
    const float *E = p; p += d * 256 * K;
    const float *W_fm = p; p += K * C;
    const float *bias = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_sq_emb = malloc(sizeof(float) * K);
    float *inter = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += tj[c];
        }

        for (int u = 0; u < K; u++) { sum_emb[u] = 0.0f; sum_sq_emb[u] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *ej = E + ((long)j * 256 + xi[j]) * K;
            for (int u = 0; u < K; u++) {
                float v = ej[u];
                sum_emb[u] += v;
                sum_sq_emb[u] += v * v;
            }
        }
        for (int u = 0; u < K; u++) inter[u] = 0.5f * (sum_emb[u] * sum_emb[u] - sum_sq_emb[u]);
        for (int c = 0; c < C; c++) {
            float acc = 0.0f;
            for (int u = 0; u < K; u++) acc += inter[u] * W_fm[(long)u * C + c];
            scores[c] += acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```