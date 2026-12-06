```hypothesis
Factorization Machine (FM) with 8 latent factors on the 14 raw byte features. It models all pairwise feature interactions via the FM trick (O(d·k) not O(d²·k)), which is critical for tabular data where categorical features interact (e.g., education × occupation). The model uses the original 14 fields (6 ordinal quantile bins, 8 categorical indices) without one-hot expansion, keeping weights small (~129 KB) and inference fast. Deterministic Adam training with L2 regularization. Failure if dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 2000 (label-mlp16).
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3130, d, k, C; float32 w0, w[d][256], V[d][256][k]."""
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


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(x, w0, w, V):
    """x: [B, d] uint8, returns logits [B]"""
    B, d = x.shape
    # linear term
    linear = w0 + w[np.arange(d), x.T].sum(axis=0)  # [B]
    # interaction term via FM trick
    V_act = V[np.arange(d), x.T].transpose(1, 0, 2)  # [B, d, k]
    sum_v = V_act.sum(axis=1)        # [B, k]
    sum_v2 = (V_act ** 2).sum(axis=1)  # [B, k]
    interaction = 0.5 * ((sum_v ** 2 - sum_v2).sum(axis=1))  # [B]
    return linear + interaction


def train_fm(X, y, k, rng):
    n, d = X.shape
    # parameters
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)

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
            B = len(yb)

            # forward
            V_act = V[np.arange(d), xb.T].transpose(1, 0, 2)  # [B, d, k]
            linear = w0 + w[np.arange(d), xb.T].sum(axis=0)
            sum_v = V_act.sum(axis=1)
            sum_v2 = (V_act ** 2).sum(axis=1)
            interaction = 0.5 * ((sum_v ** 2 - sum_v2).sum(axis=1))
            logit = linear + interaction
            prob = sigmoid(logit)
            dlogit = (prob - yb).astype(np.float32)  # [B]

            # gradients
            gw0 = dlogit.mean()
            # linear weights gradient
            gw = np.zeros_like(w)
            for j in range(d):
                np.add.at(gw[j], xb[:, j], dlogit)
            # V gradient
            gV = np.zeros_like(V)
            # dlogit[:,None,None] * (sum_v[:,None,:] - V_act) -> [B, d, k]
            grad_V_act = dlogit[:, None, None] * (sum_v[:, None, :] - V_act)
            for j in range(d):
                np.add.at(gV[j], xb[:, j], grad_V_act[:, j, :])

            # L2 regularization
            gw += L2 * w
            gV += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * gw0
            v_w0 = 0.999 * v_w0 + 0.001 * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (math.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)
            # w
            m_w = 0.9 * m_w + 0.1 * gw
            v_w = 0.999 * v_w + 0.001 * gw * gw
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
            # V
            m_V = 0.9 * m_V + 0.1 * gV
            v_V = 0.999 * v_V + 0.001 * gV * gV
            V -= LR * (m_V / (1 - 0.9 ** t)) / (np.sqrt(v_V / (1 - 0.999 ** t)) + 1e-8)

    return w0, w, V


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    w0, w, V = train_fm(X, y, K, rng)

    # pack weights: magic, d, k, C, w0, w[d][256], V[d][256][k]
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0 or 1). */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k != 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;                    // [d][256]
    const float *V = w + d * 256;              // [d][256][k]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float linear = w0;
        float sum_v[8] = {0}, sum_v2[8] = {0};
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += w[j * 256 + v];
            const float *Vjv = V + (j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = Vjv[f];
                sum_v[f] += val;
                sum_v2[f] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < k; f++) interaction += sum_v[f] * sum_v[f] - sum_v2[f];
        interaction *= 0.5f;
        float logit = linear + interaction;
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```