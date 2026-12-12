```hypothesis
Family: label-fm (Factorization Machine). FMs capture pairwise feature interactions with O(d*k) parameters, well-suited for tabular data like Adult where interactions (e.g., education×occupation) matter. With embedding dim k=8, the model is tiny (~130 KB) and inference is ~14*k FLOPs/item. It should beat label-linear (0.8524) and approach label-mlp16 (0.8591) at lower cost. Failure if dev accuracy ≤ 0.8524 or Ir/item ≥ 2325.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 20
K_CHOICES = [4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def fm_forward(X, bias, linear, emb, k):
    n, d = X.shape
    lin = bias + np.sum(linear[np.arange(d), X.T], axis=0)
    sum_emb = np.zeros((n, k), dtype=np.float32)
    sum_emb_sq = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        e = emb[j, X[:, j]]
        sum_emb += e
        sum_emb_sq += e * e
    fm = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    return lin + fm


def train_fm(X, y, k, rng, n_epochs=EPOCHS, batch=BATCH, lr=LR, l2=L2):
    n, d = X.shape
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    emb = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)

    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]
            yb = y[idx]
            bsz = len(idx)

            lin = bias + np.sum(linear[np.arange(d), xb.T], axis=0)
            sum_emb = np.zeros((bsz, k), dtype=np.float32)
            sum_emb_sq = np.zeros((bsz, k), dtype=np.float32)
            for j in range(d):
                e = emb[j, xb[:, j]]
                sum_emb += e
                sum_emb_sq += e * e
            fm = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            logits = lin + fm

            probs = sigmoid(logits)
            grad = (probs - yb).astype(np.float32)

            g_bias = grad.mean()

            g_lin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_lin[j, v] = grad[mask].mean()

            g_emb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        sum_emb_masked = sum_emb[mask]
                        emb_jv = emb[j, v]
                        g_emb[j, v] = np.mean((sum_emb_masked - emb_jv) * grad[mask, None], axis=0)

            g_lin += l2 * linear
            g_emb += l2 * emb

            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= lr * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + eps)

            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= lr * (m_lin / (1 - beta1**t)) / (np.sqrt(v_lin / (1 - beta2**t)) + eps)

            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            emb -= lr * (m_emb / (1 - beta1**t)) / (np.sqrt(v_emb / (1 - beta2**t)) + eps)

    return bias, linear, emb


def evaluate(X, y, bias, linear, emb, k):
    logits = fm_forward(X, bias, linear, emb, k)
    preds = (logits > 0).astype(np.int64)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    n = len(X)
    n_train = int(0.8 * n)
    train_idx = np.arange(n_train)
    valid_idx = np.arange(n_train, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_valid, y_valid = X[valid_idx], y[valid_idx]

    rng = np.random.default_rng(SEED)

    best_k = 8
    best_acc = -1.0

    for k in K_CHOICES:
        print(f"Trying k={k}", file=sys.stderr)
        bias, linear, emb = train_fm(X_train, y_train, k, rng)
        acc = evaluate(X_valid, y_valid, bias, linear, emb, k)
        print(f"  valid acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_k = k

    print(f"Best k={best_k}, acc={best_acc:.4f}", file=sys.stderr)

    rng = np.random.default_rng(SEED)
    bias, linear, emb = train_fm(X, y, best_k, rng)

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, best_k, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()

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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k < 1 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * k * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_emb_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float logit = bias;
        for (int f = 0; f < k; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = e[f];
                sum_emb[f] += val;
                sum_emb_sq[f] += val * val;
            }
        }

        float fm = 0.0f;
        for (int f = 0; f < k; f++) {
            fm += sum_emb[f] * sum_emb[f] - sum_emb_sq[f];
        }
        logit += 0.5f * fm;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sum_emb);
    free(sum_emb_sq);
    return 0;
}
```