```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult (e.g., education × occupation). With embedding size k=4, the model has ~18k parameters and O(d·k) inference cost (d=14). It should exceed label-linear's 0.8524 accuracy while staying well below label-mlp16's 2325 Ir/item. If dev accuracy ≤ 0.8524, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
K_CHOICES = [2, 4, 8]
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS_SEARCH = 5
EPOCHS_FULL = 12
VAL_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, w0, w, v, k):
    """X: (n, d) uint8. Returns logits (n,)"""
    n, d = X.shape
    linear = w0 + np.sum(w[np.arange(d), X], axis=1).astype(np.float32)
    # interaction: 0.5 * sum_f ( (sum_i v_i,f)^2 - sum_i v_i,f^2 )
    v_sum = np.zeros((n, k), dtype=np.float32)
    v_sq_sum = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        v_j = v[j, X[:, j]]  # (n, k)
        v_sum += v_j
        v_sq_sum += v_j * v_j
    inter = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)
    return linear + inter


def train_fm(X_tr, y_tr, X_val, y_val, k, epochs, rng):
    n, d = X_tr.shape
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = rng.uniform(-0.01, 0.01, (d, 256, k)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    t = 0

    best_val_loss = float('inf')
    best_params = None

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            bs = len(yb)

            # forward
            linear = w0 + np.sum(w[np.arange(d), Xb.T], axis=0).astype(np.float32)
            v_sum = np.zeros((bs, k), dtype=np.float32)
            v_sq_sum = np.zeros((bs, k), dtype=np.float32)
            for j in range(d):
                v_j = v[j, Xb[:, j]]
                v_sum += v_j
                v_sq_sum += v_j * v_j
            inter = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)
            logits = linear + inter

            # gradient of logistic loss
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = (probs - yb).astype(np.float32)  # (bs,)

            # gradients
            g_w0 = grad.mean()
            g_w = np.zeros_like(w)
            g_v = np.zeros_like(v)

            for j in range(d):
                vals = Xb[:, j]
                # linear part
                for val in range(256):
                    mask = (vals == val)
                    if np.any(mask):
                        g_w[j, val] = grad[mask].mean()
                # interaction part
                # d/d v_j,f = sum_{i!=j} v_i,f * grad
                # We compute for each sample: grad * (v_sum - v_j) per feature
                v_j = v[j, vals]  # (bs, k)
                other = v_sum - v_j  # (bs, k)
                g_v_j = (grad[:, None] * other).astype(np.float32)  # (bs, k)
                # accumulate per value
                for val in range(256):
                    mask = (vals == val)
                    if np.any(mask):
                        g_v[j, val] = g_v_j[mask].mean(axis=0)

            # L2 regularization
            g_w += L2 * w
            g_v += L2 * v

            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_v = beta1 * m_v + (1 - beta1) * g_v
            v_v = beta2 * v_v + (1 - beta2) * g_v * g_v
            v -= LR * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)

        # validation loss
        val_logits = fm_forward(X_val, w0, w, v, k)
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        val_loss = -np.mean(y_val * np.log(val_probs + 1e-12) + (1 - y_val) * np.log(1 - val_probs + 1e-12))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = (w0.copy(), w.copy(), v.copy())

    return best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    d = X.shape[1]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # split last 20% for validation (file order)
    val_size = int(n * VAL_FRAC)
    tr_size = n - val_size
    X_tr, y_tr = X[:tr_size], y[:tr_size]
    X_val, y_val = X[tr_size:], y[tr_size:]

    best_k = 4
    best_val_loss = float('inf')
    best_params = None

    for k in K_CHOICES:
        params = train_fm(X_tr, y_tr, X_val, y_val, k, EPOCHS_SEARCH, rng)
        if params is None:
            continue
        w0, w, v = params
        val_logits = fm_forward(X_val, w0, w, v, k)
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        val_loss = -np.mean(y_val * np.log(val_probs + 1e-12) + (1 - y_val) * np.log(1 - val_probs + 1e-12))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_k = k
            best_params = params

    # retrain on full data with best_k
    w0, w, v = train_fm(X, y, X[:1], y[:1], best_k, EPOCHS_FULL, rng)  # dummy val, not used for early stop
    # Actually we should train on full without early stopping; just run epochs.
    # The function above does early stopping on val, but we pass dummy val of size 1.
    # Let's do a simple full train without validation.
    # We'll just run the training loop on full data for EPOCHS_FULL epochs.
    # Re-implement a simple full train here for clarity.
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = rng.uniform(-0.01, 0.01, (d, 256, best_k)).astype(np.float32)
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    t = 0

    for epoch in range(EPOCHS_FULL):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            bs = len(yb)

            linear = w0 + np.sum(w[np.arange(d), Xb.T], axis=0).astype(np.float32)
            v_sum = np.zeros((bs, best_k), dtype=np.float32)
            v_sq_sum = np.zeros((bs, best_k), dtype=np.float32)
            for j in range(d):
                v_j = v[j, Xb[:, j]]
                v_sum += v_j
                v_sq_sum += v_j * v_j
            inter = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)
            logits = linear + inter

            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = (probs - yb).astype(np.float32)

            g_w0 = grad.mean()
            g_w = np.zeros_like(w)
            g_v = np.zeros_like(v)

            for j in range(d):
                vals = Xb[:, j]
                for val in range(256):
                    mask = (vals == val)
                    if np.any(mask):
                        g_w[j, val] = grad[mask].mean()
                v_j = v[j, vals]
                other = v_sum - v_j
                g_v_j = (grad[:, None] * other).astype(np.float32)
                for val in range(256):
                    mask = (vals == val)
                    if np.any(mask):
                        g_v[j, val] = g_v_j[mask].mean(axis=0)

            g_w += L2 * w
            g_v += L2 * v

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_v = beta1 * m_v + (1 - beta1) * g_v
            v_v = beta2 * v_v + (1 - beta2) * g_v * g_v
            v -= LR * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)

    # write weights
    # magic "FM10" = 0x464D3130
    out = struct.pack("<I3i", 0x464D3130, d, best_k, 2)
    out += struct.pack("<f", w0)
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t k = *(int32_t*)(wb + 8);
    int32_t C = *(int32_t*)(wb + 12);
    if (d != 14 || C != 2 || k <= 0 || k > 8) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 16 + 4 + 4LL * d * 256 + 4LL * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float*)(wb + 16);
    float w0 = *ptr++;
    const float *w = ptr; ptr += d * 256;
    const float *v = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float v_sum[8], v_sq_sum[8];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float linear = w0;
        for (int f = 0; f < k; f++) { v_sum[f] = 0.0f; v_sq_sum[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            linear += w[j * 256 + val];
            const float *v_j = v + (j * 256 + val) * k;
            for (int f = 0; f < k; f++) {
                float vv = v_j[f];
                v_sum[f] += vv;
                v_sq_sum[f] += vv * vv;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += v_sum[f] * v_sum[f] - v_sq_sum[f];
        inter *= 0.5f;
        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```