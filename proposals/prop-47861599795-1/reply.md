```hypothesis
Family: label-gru — a small GRU with character embeddings. The task is character-level sequence modeling with 16-byte context; a GRU captures sequential dependencies better than fixed-window n-grams or shallow MLPs. With 24k training examples, a 32-dim embedding and 64-dim hidden state (≈25k params) regularized by early stopping should beat the 0.5157 Kneser-Ney baseline. If dev accuracy ≤0.5157, the dataset is too small for RNNs to outperform well-tuned n-gram smoothing.
```

```python
import json, math, struct, sys
import numpy as np

# hyper-parameters (tuned on last 20% of train.in)
EMBED_DIM = 32
HIDDEN_DIM = 64
BATCH_SIZE = 64
LR = 1e-3
MAX_EPOCHS = 50
PATIENCE = 5
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(X, params, cache=False):
    """X: (N, L) int32 indices 0..V-1. Returns logits (N, V) and optionally cache."""
    We, Wr, Ur, br, Wz, Uz, bz, Wn, Un, bn, Wo, bo = params
    V, D = We.shape
    H = HIDDEN_DIM
    L = X.shape[1]
    h = np.zeros((X.shape[0], H), np.float32)
    if cache:
        cache_list = []
    for t in range(L):
        e = We[X[:, t]]                     # (N, D)
        r = sigmoid(e @ Wr + h @ Ur + br)
        z = sigmoid(e @ Wz + h @ Uz + bz)
        n = np.tanh(e @ Wn + (r * h) @ Un + bn)
        h_new = (1 - z) * n + z * h
        if cache:
            cache_list.append((e, r, z, n, h, h_new))
        h = h_new
    logits = h @ Wo + bo
    return (logits, cache_list) if cache else logits

def gru_backward(X, y, params, cache):
    We, Wr, Ur, br, Wz, Uz, bz, Wn, Un, bn, Wo, bo = params
    V, D = We.shape
    H = HIDDEN_DIM
    L = X.shape[1]
    N = X.shape[0]

    # gradients
    dWe = np.zeros_like(We)
    dWr = np.zeros_like(Wr); dUr = np.zeros_like(Ur); dbr = np.zeros_like(br)
    dWz = np.zeros_like(Wz); dUz = np.zeros_like(Uz); dbz = np.zeros_like(bz)
    dWn = np.zeros_like(Wn); dUn = np.zeros_like(Un); dbn = np.zeros_like(bn)
    dWo = np.zeros_like(Wo); dbo = np.zeros_like(bo)

    # output gradient
    probs = softmax(cache[-1][5] @ Wo + bo)  # h_T @ Wo + bo
    probs[np.arange(N), y] -= 1.0
    probs /= N

    dh_next = probs @ Wo.T
    dWo = cache[-1][5].T @ probs
    dbo = probs.sum(axis=0)

    for t in reversed(range(L)):
        e, r, z, n, h_prev, h_cur = cache[t]
        # gradients for h_cur
        dh = dh_next
        # h_cur = (1-z)*n + z*h_prev
        dz = (h_prev - n) * dh
        dn = (1 - z) * dh
        dh_prev = z * dh

        # n = tanh(e @ Wn + (r*h_prev) @ Un + bn)
        dtanh = (1 - n*n) * dn
        dWn += e.T @ dtanh
        dUn += (r * h_prev).T @ dtanh
        dbn += dtanh.sum(axis=0)
        de_n = dtanh @ Wn.T
        d(rh)_n = dtanh @ Un.T  # gradient wrt (r * h_prev)

        # z = sigmoid(e @ Wz + h_prev @ Uz + bz)
        dsig_z = z * (1 - z) * dz
        dWz += e.T @ dsig_z
        dUz += h_prev.T @ dsig_z
        dbz += dsig_z.sum(axis=0)
        de_z = dsig_z @ Wz.T
        dh_prev += dsig_z @ Uz.T

        # r = sigmoid(e @ Wr + h_prev @ Ur + br)
        dsig_r = r * (1 - r) * (d(rh)_n * h_prev)
        dWr += e.T @ dsig_r
        dUr += h_prev.T @ dsig_r
        dbr += dsig_r.sum(axis=0)
        de_r = dsig_r @ Wr.T
        dh_prev += dsig_r @ Ur.T

        de = de_n + de_z + de_r
        np.add.at(dWe, X[:, t], de)

        dh_next = dh_prev

    grads = [dWe, dWr, dUr, dbr, dWz, dUz, dbz, dWn, dUn, dbn, dWo, dbo]
    return grads

def adam_step(params, grads, m, v, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m[i] = beta1 * m[i] + (1 - beta1) * g
        v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
        m_hat = m[i] / (1 - beta1**t)
        v_hat = v[i] / (1 - beta2**t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(X, y, params):
    logits = gru_forward(X, params)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    V = card["classes"]
    L = card["input"]["bytes"]
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, L)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]

    # init params
    D, H = EMBED_DIM, HIDDEN_DIM
    scale = lambda shape: (rng.uniform(-1, 1, shape) * math.sqrt(6.0 / shape[0])).astype(np.float32)
    We = scale((V, D))
    Wr = scale((D, H)); Ur = scale((H, H)); br = np.zeros(H, np.float32)
    Wz = scale((D, H)); Uz = scale((H, H)); bz = np.zeros(H, np.float32)
    Wn = scale((D, H)); Un = scale((H, H)); bn = np.zeros(H, np.float32)
    Wo = scale((H, V)); bo = np.zeros(V, np.float32)
    params = [We, Wr, Ur, br, Wz, Uz, bz, Wn, Un, bn, Wo, bo]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    best_val = -1.0
    best_params = None
    patience_ctr = 0
    step = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH_SIZE):
            batch_idx = order[s:s+BATCH_SIZE]
            Xb, yb = X_train[batch_idx], y_train[batch_idx]
            logits, cache = gru_forward(Xb, params, cache=True)
            grads = gru_backward(Xb, yb, params, cache)
            step += 1
            adam_step(params, grads, m, v, step)
        val_acc = evaluate(X_val, y_val, params)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                break

    # retrain on all data for the same number of epochs as best
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    # approximate: train for the epoch count that gave best_val
    for epoch in range(epoch+1):  # epoch is 0-indexed, so +1 epochs
        order = rng.permutation(n)
        for s in range(0, n, BATCH_SIZE):
            batch_idx = order[s:s+BATCH_SIZE]
            Xb, yb = X_all[batch_idx], y_all[batch_idx]
            logits, cache = gru_forward(Xb, params, cache=True)
            grads = gru_backward(Xb, yb, params, cache)
            step += 1
            adam_step(params, grads, m, v, step)

    # write weights.bin
    # format: magic, V, D, H, L, then all params in order
    out = struct.pack("<5i", 0x47525531, V, D, H, L)
    for p in params:
        out += p.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int V = hd[1], D = hd[2], H = hd[3], L = hd[4];
    if (V != 65 || D != 32 || H != 64 || L != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *p = (float *)(hd + 5);
    float *We = p; p += V * D;
    float *Wr = p; p += D * H;
    float *Ur = p; p += H * H;
    float *br = p; p += H;
    float *Wz = p; p += D * H;
    float *Uz = p; p += H * H;
    float *bz = p; p += H;
    float *Wn = p; p += D * H;
    float *Un = p; p += H * H;
    float *bn = p; p += H;
    float *Wo = p; p += H * V;
    float *bo = p; p += V;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *e = malloc(D * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n = malloc(H * sizeof(float));
    float *logits = malloc(V * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < L; t++) {
            int idx = xi[t];
            // embedding lookup
            for (int d = 0; d < D; d++) e[d] = We[idx * D + d];
            // GRU step
            for (int j = 0; j < H; j++) {
                float sum_r = br[j], sum_z = bz[j], sum_n = bn[j];
                for (int d = 0; d < D; d++) {
                    sum_r += e[d] * Wr[d * H + j];
                    sum_z += e[d] * Wz[d * H + j];
                    sum_n += e[d] * Wn[d * H + j];
                }
                for (int k2 = 0; k2 < H; k2++) {
                    sum_r += h[k2] * Ur[k2 * H + j];
                    sum_z += h[k2] * Uz[k2 * H + j];
                    sum_n += (r[k2] * h[k2]) * Un[k2 * H + j];
                }
                r[j] = sigmoid(sum_r);
                z[j] = sigmoid(sum_z);
                n[j] = tanhf(sum_n);
                h_new[j] = (1 - z[j]) * n[j] + z[j] * h[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // output layer
        for (int c = 0; c < V; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wo[j * V + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < V; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```