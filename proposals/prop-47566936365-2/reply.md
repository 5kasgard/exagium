```hypothesis
Family: label-fm (Factorization Machine). Adult income prediction benefits from pairwise feature interactions (e.g., education × occupation). A degree-2 FM with low-rank embeddings captures these with O(14·d) parameters and inference cost. We tune embedding dimension d on the last 20% of train.in, then train on all data. Expected to exceed label-linear (0.8524) by modeling interactions while staying faster than label-gbdt. Failure: dev accuracy ≤ label-linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS_TUNE = 10
EPOCHS_FULL = 30
D_CANDIDATES = [4, 8, 16, 32]

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def compute_score(X, w0, w, v, d):
    n, n_feat = X.shape
    linear = w0 + np.sum(w[np.arange(n_feat)[:,None], X.T], axis=0)
    sum_e = np.zeros((n, d), dtype=np.float32)
    sum_sq = np.zeros(n, dtype=np.float32)
    for i in range(n_feat):
        v_i = v[i, X[:,i]]
        sum_e += v_i
        sum_sq += np.sum(v_i**2, axis=1)
    interaction = 0.5 * (np.sum(sum_e**2, axis=1) - sum_sq)
    return linear + interaction

def train_fm(X, y, d, epochs, batch_size, lr, l2, seed):
    n, n_feat = X.shape
    rng = np.random.default_rng(seed)
    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, (n_feat, 256)).astype(np.float32)
    v = rng.normal(0, 0.01, (n_feat, 256, d)).astype(np.float32)
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_v = np.zeros_like(v)
    v_v = np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start+batch_size]
            xb = X[idx]
            yb = y[idx]
            linear = w0 + np.sum(w[np.arange(n_feat)[:,None], xb.T], axis=0)
            sum_e = np.zeros((len(idx), d), dtype=np.float32)
            sum_sq = np.zeros(len(idx), dtype=np.float32)
            for i in range(n_feat):
                v_i = v[i, xb[:,i]]
                sum_e += v_i
                sum_sq += np.sum(v_i**2, axis=1)
            interaction = 0.5 * (np.sum(sum_e**2, axis=1) - sum_sq)
            score = linear + interaction
            p = sigmoid(score)
            grad = p - yb
            grad_w0 = np.mean(grad)
            grad_w = np.zeros_like(w)
            for i in range(n_feat):
                np.add.at(grad_w[i], xb[:,i], grad)
            grad_w /= len(idx)
            grad_v = np.zeros_like(v)
            for i in range(n_feat):
                v_i = v[i, xb[:,i]]
                factor = grad[:,None] * (sum_e - v_i)
                np.add.at(grad_v[i], xb[:,i], factor)
            grad_v /= len(idx)
            grad_w0 += l2 * w0
            grad_w += l2 * w
            grad_v += l2 * v
            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (grad_w0 ** 2)
            w0 -= lr * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * (grad_w ** 2)
            w -= lr * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            m_v = beta1 * m_v + (1 - beta1) * grad_v
            v_v = beta2 * v_v + (1 - beta2) * (grad_v ** 2)
            v -= lr * (m_v / (1 - beta1**t)) / (np.sqrt(v_v / (1 - beta2**t)) + eps)
    return w0, w, v

def accuracy(X, y, w0, w, v, d):
    score = compute_score(X, w0, w, v, d)
    pred = (score > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X_all.shape[0]
    n_feat = card["input"]["bytes"]
    split = int(0.8 * n_total)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]
    
    best_d = None
    best_acc = -1
    
    for d in D_CANDIDATES:
        w0, w, v = train_fm(X_train, y_train, d, EPOCHS_TUNE, BATCH, LR, L2, SEED)
        acc = accuracy(X_tune, y_tune, w0, w, v, d)
        print(f"d={d}, tune_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_d = d
    
    print(f"Best d={best_d}, acc={best_acc:.4f}", file=sys.stderr)
    w0, w, v = train_fm(X_all, y_all, best_d, EPOCHS_FULL, BATCH, LR, L2, SEED)
    
    magic = 0x464D5F31
    n_classes = 2
    out = struct.pack("<4i", magic, n_feat, best_d, n_classes)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += w.astype(np.float32).tobytes()
    out += v.astype(np.float32).tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], d = hd[2], n_classes = hd[3];
    if (n_feat != 14 || d <= 0 || n_classes != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * n_feat * 256 + 4L * n_feat * 256 * d;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }
    float *params = (float *)(wb + 16);
    float w0 = params[0];
    float *w = params + 1;
    float *v = w + n_feat * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_feat) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_feat); return 3; }
        float linear = w0;
        for (int j = 0; j < d; j++) sum_e[j] = 0.0f;
        float sum_sq = 0.0f;
        for (int j = 0; j < n_feat; j++) {
            uint8_t val = xi[j];
            linear += w[j * 256 + val];
            float *v_ptr = v + (j * 256 + val) * d;
            for (int k = 0; k < d; k++) {
                float v_ik = v_ptr[k];
                sum_e[k] += v_ik;
                sum_sq += v_ik * v_ik;
            }
        }
        float interaction = 0.0f;
        for (int k = 0; k < d; k++) interaction += sum_e[k] * sum_e[k];
        interaction = 0.5f * (interaction - sum_sq);
        float score = linear + interaction;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```