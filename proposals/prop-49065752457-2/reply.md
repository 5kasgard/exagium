```hypothesis
We propose a Factorization Machine family "label-fm". FM captures pairwise feature interactions via low-rank embeddings, crucial for tabular data like Adult where interactions (e.g., education×occupation) matter. With embedding dimension K=8, it adds only ~32K parameters over linear, keeping inference fast (O(d·K) per sample). We expect it to beat label-linear (0.8524) and approach label-gbdt (0.8664) at similar cost to label-mlp16. If dev accuracy ≤0.8524 or Ir/item >2000, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def compute_score(X, linear, embed, K):
    n, d = X.shape
    lin = np.zeros(n, dtype=np.float32)
    for j in range(d):
        lin += linear[j, X[:, j]]
    sum_emb = np.zeros((n, K), dtype=np.float32)
    sum_emb_sq = np.zeros((n, K), dtype=np.float32)
    for j in range(d):
        emb = embed[j, X[:, j]]
        sum_emb += emb
        sum_emb_sq += emb * emb
    interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    return lin + interaction

def train_fm(X_train, y_train, X_val, y_val, K, lr, epochs, batch_size, l2, rng, early_stop=True):
    n, d = X_train.shape
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    m_lin = np.zeros_like(linear); v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(embed); v_emb = np.zeros_like(embed)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val_acc = -1
    best_epoch = 0
    best_linear = None
    best_embed = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s+batch_size]
            xb = X_train[idx]; yb = y_train[idx]
            bsz = len(idx)
            lin = np.zeros(bsz, dtype=np.float32)
            for j in range(d):
                lin += linear[j, xb[:, j]]
            sum_emb = np.zeros((bsz, K), dtype=np.float32)
            sum_emb_sq = np.zeros((bsz, K), dtype=np.float32)
            for j in range(d):
                emb = embed[j, xb[:, j]]
                sum_emb += emb
                sum_emb_sq += emb * emb
            interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            scores = lin + interaction
            preds = sigmoid(scores)
            grad_score = (preds - yb).astype(np.float32)
            grad_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(grad_lin[j], xb[:, j], grad_score)
            grad_lin /= bsz
            grad_lin += l2 * linear
            grad_emb = np.zeros_like(embed)
            for j in range(d):
                emb_j = embed[j, xb[:, j]]
                factor = grad_score[:, None] * (sum_emb - emb_j)
                for k in range(K):
                    np.add.at(grad_emb[j, :, k], xb[:, j], factor[:, k])
            grad_emb /= bsz
            grad_emb += l2 * embed
            t += 1
            m_lin = beta1 * m_lin + (1 - beta1) * grad_lin
            v_lin = beta2 * v_lin + (1 - beta2) * (grad_lin * grad_lin)
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= lr * m_hat / (np.sqrt(v_hat) + eps)
            m_emb = beta1 * m_emb + (1 - beta1) * grad_emb
            v_emb = beta2 * v_emb + (1 - beta2) * (grad_emb * grad_emb)
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            embed -= lr * m_hat / (np.sqrt(v_hat) + eps)
        if early_stop and X_val is not None:
            val_scores = compute_score(X_val, linear, embed, K)
            val_preds = (val_scores > 0).astype(np.int64)
            val_acc = np.mean(val_preds == y_val)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                best_linear = linear.copy()
                best_embed = embed.copy()
    if early_stop and X_val is not None:
        return best_linear, best_embed, best_epoch
    else:
        return linear, embed, epochs

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_train = int(0.8 * n)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]
    K_list = [4, 8, 16]
    lr_list = [0.01, 0.005]
    epochs = 30
    batch_size = 256
    l2 = 1e-4
    best_val_acc = -1
    best_params = None
    best_epoch = 0
    best_linear = None
    best_embed = None
    for K in K_list:
        for lr in lr_list:
            rng = np.random.default_rng(SEED)
            linear, embed, epoch = train_fm(X_train, y_train, X_val, y_val, K, lr, epochs, batch_size, l2, rng, early_stop=True)
            val_scores = compute_score(X_val, linear, embed, K)
            val_preds = (val_scores > 0).astype(np.int64)
            val_acc = np.mean(val_preds == y_val)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = (K, lr)
                best_epoch = epoch
                best_linear = linear
                best_embed = embed
    K, lr = best_params
    rng = np.random.default_rng(SEED)
    linear, embed, _ = train_fm(X, y, None, None, K, lr, best_epoch, batch_size, l2, rng, early_stop=False)
    magic = 0x464D3130
    C = 2
    out = struct.pack("<4I", magic, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K <= 0 || K > 64) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb_sq = malloc(sizeof(float) * K);
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = 0.0f;
        for (int j = 0; j < d; j++) {
            score += linear[(long)j * 256 + xi[j]];
        }
        for (int kk = 0; kk < K; kk++) {
            sum_emb[kk] = 0.0f;
            sum_emb_sq[kk] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *emb = embed + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = emb[kk];
                sum_emb[kk] += v;
                sum_emb_sq[kk] += v * v;
            }
        }
        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            interaction += sum_emb[kk] * sum_emb[kk] - sum_emb_sq[kk];
        }
        score += 0.5f * interaction;
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    free(sum_emb);
    free(sum_emb_sq);
    return 0;
}
```