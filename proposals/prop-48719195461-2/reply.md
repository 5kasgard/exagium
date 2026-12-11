```hypothesis
Family: label-fm (Factorization Machine, degree-2). Adult has strong feature interactions
(education×occupation, marital-status×relationship); FM captures all pairwise interactions
with O(k·d) parameters via field-aware embeddings. Binary logistic loss, Adam, k tuned on
last 20% of train.in. Beats label-linear (0.8524) if dev accuracy ≥ 0.855; fails if ≤ 0.852
or inference cost > 2× label-linear without accuracy gain.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-2, 1e-5, 256, 20
K_CANDIDATES = [4, 8, 16, 32]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def train_fm(X, y, k, rng, steps):
    n, d = X.shape
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, k)) * np.sqrt(2.0 / k)).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            bs = len(x)

            v_sum = np.zeros((bs, k), dtype=np.float32)
            v_sq_sum = np.zeros(bs, dtype=np.float32)
            w_sum = np.full(bs, w0, dtype=np.float32)

            for j in range(d):
                xj = x[:, j]
                w_sum += w[j, xj]
                vj = v[j, xj]
                v_sum += vj
                v_sq_sum += np.sum(vj * vj, axis=1)

            inter = 0.5 * (np.sum(v_sum * v_sum, axis=1) - v_sq_sum)
            logits = w_sum + inter
            p = sigmoid(logits)
            grad = (p - yy).astype(np.float32)

            t += 1
            b1, b2 = 0.9, 0.999
            eps = 1e-8

            gw0 = grad.mean()
            m_w0 = b1 * m_w0 + (1 - b1) * gw0
            v_w0 = b2 * v_w0 + (1 - b2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - b1 ** t)) / (np.sqrt(v_w0 / (1 - b2 ** t)) + eps)

            for j in range(d):
                xj = x[:, j]
                gw = np.zeros(256, dtype=np.float32)
                gv = np.zeros((256, k), dtype=np.float32)
                np.add.at(gw, xj, grad)
                vj_all = v[j, xj]
                v_sum_j = v_sum - vj_all
                for u in range(k):
                    np.add.at(gv[:, u], xj, grad * v_sum_j[:, u])
                gw /= bs
                gv /= bs
                gw += L2 * w[j]
                gv += L2 * v[j]

                m_w[j] = b1 * m_w[j] + (1 - b1) * gw
                v_w[j] = b2 * v_w[j] + (1 - b2) * gw * gw
                w[j] -= LR * (m_w[j] / (1 - b1 ** t)) / (np.sqrt(v_w[j] / (1 - b2 ** t)) + eps)

                m_v[j] = b1 * m_v[j] + (1 - b1) * gv
                v_v[j] = b2 * v_v[j] + (1 - b2) * gv * gv
                v[j] -= LR * (m_v[j] / (1 - b1 ** t)) / (np.sqrt(v_v[j] / (1 - b2 ** t)) + eps)

    return w0, w, v


def eval_fm(X, y, w0, w, v):
    n, d = X.shape
    v_sum = np.zeros((n, v.shape[2]), dtype=np.float32)
    v_sq_sum = np.zeros(n, dtype=np.float32)
    w_sum = np.full(n, w0, dtype=np.float32)
    for j in range(d):
        xj = X[:, j]
        w_sum += w[j, xj]
        vj = v[j, xj]
        v_sum += vj
        v_sq_sum += np.sum(vj * vj, axis=1)
    inter = 0.5 * (np.sum(v_sum * v_sum, axis=1) - v_sq_sum)
    logits = w_sum + inter
    p = sigmoid(logits)
    pred = (p > 0.5).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape

    split = int(n * 0.8)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    steps = max(1, (EPOCHS * len(X_tr)) // BATCH)

    best_k, best_acc = 8, -1.0
    for k in K_CANDIDATES:
        r = np.random.default_rng(SEED + k)
        w0, w, v = train_fm(X_tr, y_tr, k, r, steps)
        acc = eval_fm(X_va, y_va, w0, w, v)
        if acc > best_acc:
            best_acc, best_k = acc, k

    rng = np.random.default_rng(SEED)
    steps = max(1, (EPOCHS * n) // BATCH)
    w0, w, v = train_fm(X, y, best_k, rng, steps)

    magic = 0x464D3231
    out = struct.pack("<4i", magic, d, best_k, 2)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k < 1 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *vsum = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float logit = w0;
        for (int u = 0; u < k; u++) vsum[u] = 0.0f;
        float vsqsum = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            logit += w[j * 256 + val];
            const float *vj = v + (j * 256 + val) * k;
            for (int u = 0; u < k; u++) {
                float vju = vj[u];
                vsum[u] += vju;
                vsqsum += vju * vju;
            }
        }

        float inter = 0.0f;
        for (int u = 0; u < k; u++) inter += vsum[u] * vsum[u];
        inter = 0.5f * (inter - vsqsum);
        logit += inter;

        float p = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```