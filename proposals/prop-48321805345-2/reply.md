```hypothesis
Family: label-fm (Factorization Machine). It captures pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult (e.g., education×occupation). It should beat label-linear (0.8524) by modeling interactions while staying fast (O(d·k) per item). If dev accuracy ≤0.8524 or inference cost >2× label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 50
SAMPLES = 600000
K_CHOICES = [4, 8, 16, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, w0, W, V, k):
    # X: (n, d) uint8
    n, d = X.shape
    linear = w0 + np.sum(W[np.arange(d), X.T], axis=0)  # (n,)
    # FM part: 0.5 * sum_f ( (sum_j V[j, x_j, f])^2 - sum_j V[j, x_j, f]^2 )
    Vx = V[np.arange(d), X.T].transpose(1, 0, 2)  # (n, d, k)
    sum_V = Vx.sum(axis=1)                       # (n, k)
    sum_sq = (Vx ** 2).sum(axis=1)               # (n, k)
    fm = 0.5 * ((sum_V ** 2) - sum_sq).sum(axis=1)
    return linear + fm

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_k, best_acc = 0, -1
    best_params = None

    for k in K_CHOICES:
        # init
        w0 = 0.0
        W = np.zeros((d, 256), np.float32)
        V = (rng.normal(0, 0.01, (d, 256, k)) * np.sqrt(2.0 / 256)).astype(np.float32)
        params = [w0, W, V]
        # Adam state
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0

        n_tr = X_tr.shape[0]
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
        for _ in range(epochs):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s + BATCH]
                xb, yb = X_tr[idx], y_tr[idx]
                bsz = len(yb)
                t += 1

                # forward
                linear = w0 + np.sum(W[np.arange(d), xb.T], axis=0)
                Vx = V[np.arange(d), xb.T].transpose(1, 0, 2)
                sum_V = Vx.sum(axis=1)
                sum_sq = (Vx ** 2).sum(axis=1)
                fm = 0.5 * ((sum_V ** 2) - sum_sq).sum(axis=1)
                logits = linear + fm

                # gradient of logistic loss
                p = 1.0 / (1.0 + np.exp(-logits))
                grad_logit = (p - yb) / bsz  # (bsz,)

                # gradients
                gw0 = grad_logit.sum()
                gW = np.zeros_like(W)
                gV = np.zeros_like(V)

                # linear part gradient
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(gW[j], vals, grad_logit)

                # FM part gradient
                # d logit / d V[j, v, f] = grad_logit * (sum_V[:, f] - Vx[:, j, f])
                for j in range(d):
                    vals = xb[:, j]
                    for f in range(k):
                        sv = sum_V[:, f]
                        vx = Vx[:, j, f]
                        g = grad_logit * (sv - vx)
                        np.add.at(gV[j, :, f], vals, g)

                # L2 regularization
                gW += L2 * W
                gV += L2 * V

                grads = [gw0, gW, gV]
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    m_hat = m[i] / (1 - 0.9 ** t)
                    v_hat = v[i] / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # evaluate on tuning
        logits_tune = fm_forward(X_tune, w0, W, V, k)
        pred = (logits_tune > 0).astype(np.int64)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_params = [w0, W, V]

    # retrain on full data with best_k
    k = best_k
    w0, W, V = best_params
    m = [np.zeros_like(p) for p in [w0, W, V]]
    v = [np.zeros_like(p) for p in [w0, W, V]]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)
            t += 1

            linear = w0 + np.sum(W[np.arange(d), xb.T], axis=0)
            Vx = V[np.arange(d), xb.T].transpose(1, 0, 2)
            sum_V = Vx.sum(axis=1)
            sum_sq = (Vx ** 2).sum(axis=1)
            fm = 0.5 * ((sum_V ** 2) - sum_sq).sum(axis=1)
            logits = linear + fm

            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p - yb) / bsz

            gw0 = grad_logit.sum()
            gW = np.zeros_like(W)
            gV = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gW[j], vals, grad_logit)
            for j in range(d):
                vals = xb[:, j]
                for f in range(k):
                    sv = sum_V[:, f]
                    vx = Vx[:, j, f]
                    g = grad_logit * (sv - vx)
                    np.add.at(gV[j, :, f], vals, g)
            gW += L2 * W
            gV += L2 * V

            grads = [gw0, gW, gV]
            for i, (p, gr) in enumerate(zip([w0, W, V], grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # magic 0x464D0001, d, k, C, then floats: w0, W[d][256], V[d][256][k]
    magic = 0x464D0001
    total_floats = 1 + d * 256 * (1 + k)
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", w0)
    out += W.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + k));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * k);
    float *sum_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float logit = w0;
        // linear part
        for (int j = 0; j < d; j++) logit += W[(long)j * 256 + xi[j]];

        // FM part
        for (int f = 0; f < k; f++) { sum_V[f] = 0.0f; sum_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                float val = v[f];
                sum_V[f] += val;
                sum_sq[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) logit += 0.5f * (sum_V[f] * sum_V[f] - sum_sq[f]);

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    free(sum_V); free(sum_sq);
    return 0;
}
```