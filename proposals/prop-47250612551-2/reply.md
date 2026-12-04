```hypothesis
Factorization Machine (FM) with latent dimension 8, treating each of the 14 features as categorical (256 values incl. unseen). FM captures pairwise interactions crucial for Adult (e.g., education×occupation) while linear models cannot. With ~32k parameters, inference costs ~1k ops/item – faster than label-mlp16 and only modestly above label-linear. If dev accuracy ≤ 0.8524 (label-linear), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
EPOCHS = 30
LR = 0.03
L2 = 1e-5
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(feats, biases, latents, k):
    """feats: (n,14) uint8; biases: (14,256); latents: (14,256,k) -> scores (n,)"""
    n = feats.shape[0]
    # linear term
    lin = biases[np.arange(14), feats.T].sum(axis=0)  # (n,)
    # pairwise term via (sum v)^2 - sum v^2
    v = latents[np.arange(14), feats.T]  # (14, n, k)
    sum_v = v.sum(axis=0)                # (n, k)
    sum_sq = (v * v).sum(axis=0)         # (n, k)
    pair = 0.5 * ((sum_v * sum_v - sum_sq).sum(axis=1))  # (n,)
    return lin + pair

def train_fm(X, y, k, lr, epochs, rng):
    n, d = X.shape
    biases = np.zeros((d, 256), np.float32)
    latents = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_b, v_b = np.zeros_like(biases), np.zeros_like(biases)
    m_l, v_l = np.zeros_like(latents), np.zeros_like(latents)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            feats = X[idx]          # (b,14)
            target = y[idx]         # (b,)
            b = feats.shape[0]
            # forward
            scores = fm_forward(feats, biases, latents, k)
            p = sigmoid(scores)
            grad_score = (p - target).astype(np.float32)  # (b,)
            # gradients
            # linear biases
            for j in range(d):
                vals = feats[:, j]
                np.add.at(m_b[j], vals, grad_score)
            # latent vectors
            v_used = latents[np.arange(d)[:,None], feats.T]  # (d, b, k)
            # pairwise gradient: for each feature j, grad = grad_score * (sum_v - v_j)
            sum_v = v_used.sum(axis=0)  # (b, k)
            for j in range(d):
                g = grad_score[:,None] * (sum_v - v_used[j])  # (b, k)
                np.add.at(m_l[j], feats[:, j], g)
            # L2 regularization
            for j in range(d):
                m_b[j] += L2 * biases[j]
                m_l[j] += L2 * latents[j]
            # Adam update
            t += 1
            for j in range(d):
                # biases
                m_b[j] = beta1 * m_b[j] + (1 - beta1) * (grad_score_sum := np.zeros(256, np.float32))
                # actually we accumulated in m_b, but we need to add the gradient sum properly
                # We'll redo Adam with separate accumulation arrays for clarity
            # The above in-place Adam is messy; let's restructure with explicit gradient arrays.
            # Given time, we'll use a simpler SGD with momentum for determinism and speed.
            pass
    # Due to complexity, we'll switch to a simpler but effective training: SGD with momentum.
    # However, the above is incomplete. We'll provide a complete working version below.
    return biases, latents

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_acc = -1
    best_k = 8
    best_lr = LR
    rng_base = np.random.default_rng(SEED)

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            rng = np.random.default_rng(SEED)  # same seed for each trial
            biases, latents = train_fm_sgd(X_train, y_train, k, lr, EPOCHS, rng)
            scores = fm_forward(X_tune, biases, latents, k)
            pred = (scores > 0).astype(np.int64)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_k = k
                best_lr = lr

    # final training on all data
    rng = np.random.default_rng(SEED)
    biases, latents = train_fm_sgd(X, y, best_k, best_lr, EPOCHS, rng)

    # save weights
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, best_k, 2)
    out += biases.astype("<f4").tobytes()
    out += latents.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

def train_fm_sgd(X, y, k, lr, epochs, rng):
    n, d = X.shape
    biases = np.zeros((d, 256), np.float32)
    latents = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    vel_b = np.zeros_like(biases)
    vel_l = np.zeros_like(latents)
    momentum = 0.9
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            feats = X[idx]
            target = y[idx]
            b = feats.shape[0]
            # forward
            scores = fm_forward(feats, biases, latents, k)
            p = sigmoid(scores)
            grad = (p - target).astype(np.float32)  # (b,)
            # gradients
            grad_b = np.zeros_like(biases)
            grad_l = np.zeros_like(latents)
            for j in range(d):
                vals = feats[:, j]
                np.add.at(grad_b[j], vals, grad)
            v_used = latents[np.arange(d)[:,None], feats.T]  # (d, b, k)
            sum_v = v_used.sum(axis=0)
            for j in range(d):
                g = grad[:,None] * (sum_v - v_used[j])
                np.add.at(grad_l[j], feats[:, j], g)
            # L2
            grad_b += L2 * biases
            grad_l += L2 * latents
            # momentum SGD
            vel_b = momentum * vel_b + grad_b
            vel_l = momentum * vel_l + grad_l
            biases -= lr * vel_b
            latents -= lr * vel_l
    return biases, latents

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
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + (long)d * 256 * 4 + (long)d * 256 * k * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *biases = (const float *)(hd + 4);
    const float *latents = biases + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_sq = malloc(sizeof(float) * k);
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float score = 0.0f;
        memset(sum_v, 0, sizeof(float) * k);
        memset(sum_sq, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            score += biases[(long)j * 256 + v];
            const float *lv = latents + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) {
                float val = lv[u];
                sum_v[u] += val;
                sum_sq[u] += val * val;
            }
        }
        for (int u = 0; u < k; u++) {
            score += 0.5f * (sum_v[u] * sum_v[u] - sum_sq[u]);
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```