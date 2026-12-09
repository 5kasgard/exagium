```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong pairwise interactions (education×occupation, marital-status×relationship) that linear models miss. FM captures all pairwise interactions with O(d·k) parameters and O(d·k) inference, so it should beat label-linear (0.8524) while staying faster than MLP/GBDT. Failure if dev accuracy ≤ 0.8524 or inference cost > 2× label-linear.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. FM with embedding dim k, logistic loss, Adam.
Exported: int32 magic 0x464D31, d, k, C; float32 w0, w[d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

K_CHOICES = [4, 8, 16, 32]
LR_CHOICES = [0.01, 0.03, 0.1]
L2_CHOICES = [1e-4, 1e-3, 1e-2]
SEED = 1
BATCH = 256
MAX_EPOCHS = 100
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_logits(X, w0, w, V, d, k):
    n = X.shape[0]
    linear = np.full(n, w0, dtype=np.float32)
    for f in range(d):
        linear += w[f, X[:, f]]
    sum_V = np.zeros((n, k), dtype=np.float32)
    sum_V2 = np.zeros((n, k), dtype=np.float32)
    for f in range(d):
        Vf = V[f, X[:, f]]
        sum_V += Vf
        sum_V2 += Vf * Vf
    inter = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)
    return linear + inter

def train_fm(X, y, d, k, lr, l2, epochs, batch, rng):
    n = X.shape[0]
    y_pm = 2 * y - 1
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X[idx]
            yb = y_pm[idx]
            bsz = len(idx)
            linear = np.full(bsz, w0, dtype=np.float32)
            for f in range(d):
                linear += w[f, xb[:, f]]
            sum_V = np.zeros((bsz, k), dtype=np.float32)
            sum_V2 = np.zeros((bsz, k), dtype=np.float32)
            for f in range(d):
                Vf = V[f, xb[:, f]]
                sum_V += Vf
                sum_V2 += Vf * Vf
            inter = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)
            logit = linear + inter
            y_logit = yb * logit
            sig = 1.0 / (1.0 + np.exp(y_logit))
            grad_logit = -yb * sig
            g_w0 = np.mean(grad_logit) + l2 * w0
            g_w = np.zeros_like(w)
            for f in range(d):
                np.add.at(g_w[f], xb[:, f], grad_logit)
            g_w /= bsz
            g_w += l2 * w
            g_V = np.zeros_like(V)
            for f in range(d):
                Vf = V[f, xb[:, f]]
                diff = sum_V - Vf
                for u in range(k):
                    np.add.at(g_V[f, :, u], xb[:, f], grad_logit * diff[:, u])
            g_V /= bsz
            g_V += l2 * V
            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= lr * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= lr * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= lr * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)
    return w0, w, V

def accuracy(X, y, w0, w, V, d, k):
    logits = compute_logits(X, w0, w, V, d, k)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = len(X_all)
    split = int(n * 0.8)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, split)))
    best_acc = -1.0
    best_params = None
    trial_idx = 0
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                trial_seed = SEED * 1000 + trial_idx
                trial_rng = np.random.default_rng(trial_seed)
                w0, w, V = train_fm(X_train, y_train, d, k, lr, l2, epochs, BATCH, trial_rng)
                acc = accuracy(X_tune, y_tune, w0, w, V, d, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                trial_idx += 1
    print(f"Best tuning acc: {best_acc:.4f} with k={best_params[0]}, lr={best_params[1]}, l2={best_params[2]}", file=sys.stderr)
    k, lr, l2 = best_params
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    final_rng = np.random.default_rng(SEED)
    w0, w, V = train_fm(X_all, y_all, d, k, lr, l2, epochs_full, BATCH, final_rng)
    out = struct.pack("<4i", 0x464D31, d, k, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class (0 or 1).
 * Weights: int32 magic 0x464D31, d, k, C; float32 w0, w[d*256], V[d*256*k]. */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k < 1 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1L + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * k);
    float *sum_V2 = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float logit = w0;
        for (int f = 0; f < d; f++) {
            logit += w[(long)f * 256 + xi[f]];
        }
        for (int u = 0; u < k; u++) {
            sum_V[u] = 0.0f;
            sum_V2[u] = 0.0f;
        }
        for (int f = 0; f < d; f++) {
            const float *Vf = V + ((long)f * 256 + xi[f]) * k;
            for (int u = 0; u < k; u++) {
                float v = Vf[u];
                sum_V[u] += v;
                sum_V2[u] += v * v;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            inter += sum_V[u] * sum_V[u] - sum_V2[u];
        }
        logit += 0.5f * inter;
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(sum_V);
    free(sum_V2);
    return 0;
}
```