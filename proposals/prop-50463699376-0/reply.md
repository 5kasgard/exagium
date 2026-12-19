```hypothesis
Family: label-conv1d (1D CNN with global max pooling). The anomaly windows are 64-sample time series where anomalies (spikes, level shifts, frequency changes) are local temporal patterns. A small convolutional layer (8 filters, kernel 3) with ReLU and global max pooling captures translation-invariant features, then a linear head classifies. This should beat the per-position linear model (label-linear) because it shares weights across time, generalizing better with few anomaly examples (~400 in train). It has only 52 parameters vs 16k, so inference is cheaper. Failure: if dev accuracy does not exceed label-linear by ≥0.5% absolute.
```
```python
import json, math, struct, sys
import numpy as np

# Architecture hyperparameters
F = 8          # number of filters
K = 3          # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
VAL_SPLIT = 0.2   # last 20% of train.in for validation (tuning split)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X.astype(np.float32) - mean) / std

def forward(X, params):
    # X: (N, d) float32 normalized
    Wc, bc, Wl, bl = params
    # convolution via sliding window view
    windows = np.lib.stride_tricks.sliding_window_view(X, K, axis=1)  # (N, d-K+1, K)
    conv = np.einsum('nij,fj->nif', windows, Wc) + bc   # (N, L, F)  L = d-K+1
    relu = np.maximum(conv, 0)
    pooled = relu.max(axis=1)                           # (N, F)
    logits = pooled @ Wl + bl                           # (N, C)
    return logits, pooled, relu, windows

def loss_and_grad(X, y, params):
    N = X.shape[0]
    logits, pooled, relu, windows = forward(X, params)
    # softmax cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    ce = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    # L2 regularization
    Wc, bc, Wl, bl = params
    reg = L2 * (np.sum(Wc*Wc) + np.sum(Wl*Wl))
    loss = ce + reg
    # gradients
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # linear layer
    dWl = pooled.T @ dlogits + 2*L2*Wl
    dbl = dlogits.sum(axis=0)
    dpooled = dlogits @ Wl.T   # (N, F)
    # max pooling: gradient only to max positions
    drelu = np.zeros_like(relu)
    # find max indices per filter per sample
    max_idx = relu.argmax(axis=1)   # (N, F)
    for n in range(N):
        for f in range(F):
            drelu[n, max_idx[n, f], f] = dpooled[n, f]
    # ReLU
    dconv = drelu * (relu > 0)
    # convolution
    dWc = np.einsum('nif,nij->fj', dconv, windows) + 2*L2*Wc
    dbc = dconv.sum(axis=(0,1))
    return loss, (dWc, dbc, dWl, dbl)

def train_step(params, grads, state, t):
    Wc, bc, Wl, bl = params
    dWc, dbc, dWl, dbl = grads
    mWc, mbc, mWl, mbl = state[0]
    vWc, vbc, vWl, vbl = state[1]
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    # update moments
    mWc = beta1*mWc + (1-beta1)*dWc; vWc = beta2*vWc + (1-beta2)*dWc*dWc
    mbc = beta1*mbc + (1-beta1)*dbc; vbc = beta2*vbc + (1-beta2)*dbc*dbc
    mWl = beta1*mWl + (1-beta1)*dWl; vWl = beta2*vWl + (1-beta2)*dWl*dWl
    mbl = beta1*mbl + (1-beta1)*dbl; vbl = beta2*vbl + (1-beta2)*dbl*dbl
    # bias correction
    mWc_hat = mWc / (1 - beta1**t); vWc_hat = vWc / (1 - beta2**t)
    mbc_hat = mbc / (1 - beta1**t); vbc_hat = vbc / (1 - beta2**t)
    mWl_hat = mWl / (1 - beta1**t); vWl_hat = vWl / (1 - beta2**t)
    mbl_hat = mbl / (1 - beta1**t); vbl_hat = vbl / (1 - beta2**t)
    # parameter update
    Wc -= LR * mWc_hat / (np.sqrt(vWc_hat) + eps)
    bc -= LR * mbc_hat / (np.sqrt(vbc_hat) + eps)
    Wl -= LR * mWl_hat / (np.sqrt(vWl_hat) + eps)
    bl -= LR * mbl_hat / (np.sqrt(vbl_hat) + eps)
    return (Wc, bc, Wl, bl), (mWc, mbc, mWl, mbl), (vWc, vbc, vWl, vbl)

def accuracy(X, y, params):
    logits, _, _, _ = forward(X, params)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # load all training data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    # split: first 80% train, last 20% validation (tuning split)
    split_idx = int(n_all * (1 - VAL_SPLIT))
    X_tr, y_tr = X_all[:split_idx], y_all[:split_idx]
    X_val, y_val = X_all[split_idx:], y_all[split_idx:]
    # global normalization stats on training split only
    mean = X_tr.mean().astype(np.float32)
    std = X_tr.std().astype(np.float32)
    if std == 0: std = 1.0
    X_tr_n = normalize(X_tr, mean, std)
    X_val_n = normalize(X_val, mean, std)
    # initialize parameters
    rng = np.random.default_rng(SEED)
    Wc = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    Wl = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    bl = np.zeros(C, np.float32)
    params = (Wc, bc, Wl, bl)
    # Adam state
    state = [(np.zeros_like(Wc), np.zeros_like(bc), np.zeros_like(Wl), np.zeros_like(bl)),
             (np.zeros_like(Wc), np.zeros_like(bc), np.zeros_like(Wl), np.zeros_like(bl))]
    # training on train split with validation for early stopping
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    t = 0
    n_tr = X_tr_n.shape[0]
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr_n[idx], y_tr[idx]
            loss, grads = loss_and_grad(Xb, yb, params)
            t += 1
            params, state[0], state[1] = train_step(params, grads, state, t)
        # validation accuracy
        val_acc = accuracy(X_val_n, y_val, params)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = tuple(p.copy() for p in params)
    print(f"Best epoch: {best_epoch}, val acc: {best_val_acc:.4f}", file=sys.stderr)
    # retrain on full training set for best_epoch epochs
    X_all_n = normalize(X_all, mean, std)
    # reinitialize
    Wc = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    Wl = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    bl = np.zeros(C, np.float32)
    params = (Wc, bc, Wl, bl)
    state = [(np.zeros_like(Wc), np.zeros_like(bc), np.zeros_like(Wl), np.zeros_like(bl)),
             (np.zeros_like(Wc), np.zeros_like(bc), np.zeros_like(Wl), np.zeros_like(bl))]
    t = 0
    n_all = X_all_n.shape[0]
    for epoch in range(best_epoch):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_all_n[idx], y_all[idx]
            loss, grads = loss_and_grad(Xb, yb, params)
            t += 1
            params, state[0], state[1] = train_step(params, grads, state, t)
    # pack weights
    Wc, bc, Wl, bl = params
    # magic: 0x434F4E56 ('CONV')
    out = struct.pack("<5i", 0x434F4E56, d, C, F, K)
    out += struct.pack("<2f", mean, std)
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int L = d - K + 1;  // 62
    // expected floats: 2 (mean,std) + F*K + F + F*C + C = 2 + 24 + 8 + 16 + 2 = 52
    long expected = 20 + 52L * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *pf = (const float *)(wb + 20);
    float mean = pf[0], std = pf[1];
    const float *Wc = pf + 2;
    const float *bc = Wc + F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // buffers
    float *inorm = malloc(d * sizeof(float));
    float *conv_out = malloc(L * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) inorm[j] = (xi[j] - mean) / std;
        // convolution + ReLU, track max per filter
        for (int f = 0; f < F; f++) pooled[f] = -1e30f;
        for (int p = 0; p < L; p++) {
            for (int f = 0; f < F; f++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += inorm[p + kk] * Wc[f * K + kk];
                }
                float val = sum > 0.0f ? sum : 0.0f;
                if (val > pooled[f]) pooled[f] = val;
            }
        }
        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * Wl[f * C + c];
            scores[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```