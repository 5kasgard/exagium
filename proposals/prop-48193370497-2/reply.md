```hypothesis
Factorization Machine with 1 latent factor (FM-1) adds pairwise feature interactions to logistic regression at near-linear inference cost (O(d) per item). On this tabular task with 6 ordinal and 8 categorical features, interactions like education×occupation or marital-status×relationship are known to be predictive. FM-1 captures these with only 2×14×256 extra parameters, keeping inference fast (~1000 Ir/item). If dev accuracy ≤0.8524 (label-linear), the interactions are not learnable with 1 factor or the linear model already saturates the signal.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
GRID = [
    {"lr": 0.1, "l2": 1e-4, "epochs": 30},
    {"lr": 0.03, "l2": 1e-4, "epochs": 40},
    {"lr": 0.01, "l2": 1e-4, "epochs": 50},
    {"lr": 0.03, "l2": 1e-3, "epochs": 40},
    {"lr": 0.01, "l2": 1e-3, "epochs": 50},
]
BATCH = 256
VAL_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_fm(X, y, val_X, val_y, lr, l2, epochs, rng):
    n, d = X.shape
    w0 = 0.0
    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val = 0.0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            b = len(idx)

            scores = np.full(b, w0, dtype=np.float32)
            sum_v = np.zeros(b, dtype=np.float32)
            sum_v2 = np.zeros(b, dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                scores += W[j, vals]
                vj = V[j, vals]
                sum_v += vj
                sum_v2 += vj * vj
            scores += 0.5 * (sum_v * sum_v - sum_v2)

            p = 1.0 / (1.0 + np.exp(-scores))
            grad = (p - yb).astype(np.float32)

            gw0 = grad.mean()
            gW = np.zeros_like(W)
            gV = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                vj = V[j, vals]
                np.add.at(gW[j], vals, grad)
                np.add.at(gV[j], vals, grad * (sum_v - vj))
            gW /= b
            gV /= b
            gW += l2 * W
            gV += l2 * V

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            W -= lr * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

        if len(val_X):
            vsc = np.full(len(val_X), w0, dtype=np.float32)
            vsum, vsum2 = np.zeros(len(val_X)), np.zeros(len(val_X))
            for j in range(d):
                vals = val_X[:, j]
                vsc += W[j, vals]
                vj = V[j, vals]
                vsum += vj
                vsum2 += vj * vj
            vsc += 0.5 * (vsum * vsum - vsum2)
            vp = 1.0 / (1.0 + np.exp(-vsc))
            vacc = ((vp > 0.5) == val_y).mean()
            if vacc > best_val:
                best_val = vacc

    return w0, W, V, best_val


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = card["input"]["bytes"], card["classes"]
    assert C == 2

    n = len(X)
    vs = int(n * VAL_FRAC)
    tr_X, val_X = X[:-vs], X[-vs:]
    tr_y, val_y = y[:-vs], y[-vs:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_model = -1, None, None
    for params in GRID:
        w0, W, V, vacc = train_fm(tr_X, tr_y, val_X, val_y,
                                  params["lr"], params["l2"], params["epochs"], rng)
        if vacc > best_acc:
            best_acc, best_params = vacc, params
            best_model = (w0, W, V)

    w0, W, V, _ = train_fm(X, y, X[:1], y[:1],
                           best_params["lr"], best_params["l2"], best_params["epochs"], rng)

    magic = 0x464D3131
    out = struct.pack("<4i", magic, d, 1, C)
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || k != 1 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 * 2;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 16);
    float w0 = *ptr++;
    float *W = ptr; ptr += d * 256;
    float *V = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = w0;
        float sum_v = 0.0f, sum_v2 = 0.0f;
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            score += W[j * 256 + val];
            float v = V[j * 256 + val];
            sum_v += v;
            sum_v2 += v * v;
        }
        score += 0.5f * (sum_v * sum_v - sum_v2);

        float p = 1.0f / (1.0f + expf(-score));
        out_byte = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```