```hypothesis
The anomaly task involves temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoids.
A tiny 1D CNN (8 filters, kernel=3, ReLU, global max pooling, linear) captures local temporal structure
better than per-position logistic regression. It should beat label-linear on dev accuracy with only ~2k
multiply-adds per item. If dev accuracy does not improve by >0.5% over label-linear, the family is not
justified for this task.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: input (64,1) -> Conv1d(1,8,k=3,pad=1) -> ReLU -> GlobalMaxPool -> Linear(8,2).
Fixed normalization: (x-127.5)/127.5. Adam lr=1e-3, L2=1e-5, batch=64, epochs=100 with early stopping on last 20%.
Exported weights: magic 0x434E4E31, int32[5] (L,Ci,Co,k,Cl), float32[Co*Ci*k], float32[Co], float32[Cl*Co], float32[Cl]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 1e-5, 64, 100, 10
Ci, Co, k, Cl = 1, 8, 3, 2
L = 64  # input length from card

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        ln = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + ln])
        i += 4 + ln
    return out

def normalize(x):  # x: (N, L) uint8 -> (N, L, 1) float32
    return ((x.astype(np.float32) - 127.5) / 127.5)[..., None]

def im2col(x, k):  # x: (N, L, Ci) -> (N, L, Ci*k)
    N, L, Ci = x.shape
    pad = k // 2
    xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, (k, Ci), axis=(1,2))
    return cols.reshape(N, L, Ci * k)

def init_params(rng):
    # He init for ReLU
    Wc = rng.normal(0, math.sqrt(2.0 / (Ci * k)), (Co, Ci * k)).astype(np.float32)
    bc = np.zeros(Co, np.float32)
    Wf = rng.normal(0, math.sqrt(2.0 / Co), (Cl, Co)).astype(np.float32)
    bf = np.zeros(Cl, np.float32)
    return [Wc, bc, Wf, bf]

def forward(params, x):
    Wc, bc, Wf, bf = params
    # x: (N, L, Ci)
    col = im2col(x, k)                 # (N, L, Ci*k)
    conv = col @ Wc.T + bc             # (N, L, Co)
    relu = np.maximum(conv, 0)
    pool = relu.max(axis=1)            # (N, Co)
    logits = pool @ Wf.T + bf          # (N, Cl)
    return logits, (col, conv, relu, pool)

def backward(params, cache, y, logits):
    Wc, bc, Wf, bf = params
    col, conv, relu, pool = cache
    N = y.shape[0]
    # softmax cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    grad_logits = probs / N
    # fc
    grad_Wf = grad_logits.T @ pool + L2 * Wf
    grad_bf = grad_logits.sum(0)
    grad_pool = grad_logits @ Wf
    # pool (max) -> relu
    grad_relu = np.zeros_like(relu)
    # scatter max gradient
    max_idx = (relu == pool[:, None, :]).argmax(axis=1)  # (N, Co)
    for n in range(N):
        for c in range(Co):
            grad_relu[n, max_idx[n, c], c] = grad_pool[n, c]
    # relu -> conv
    grad_conv = grad_relu * (conv > 0)
    # conv -> col
    grad_col = grad_conv @ Wc
    # col -> x (we don't need grad_x)
    # conv -> Wc, bc
    grad_Wc = grad_conv.transpose(0,2,1).reshape(-1, Co).T @ col.reshape(-1, Ci*k) / N + L2 * Wc
    grad_bc = grad_conv.sum(axis=(0,1)) / N
    return [grad_Wc.astype(np.float32), grad_bc.astype(np.float32),
            grad_Wf.astype(np.float32), grad_bf.astype(np.float32)]

def accuracy(params, X, y):
    logits, _ = forward(params, X)
    return (logits.argmax(1) == y).mean()

def train_step(params, state, X, y, t):
    logits, cache = forward(params, X)
    grads = backward(params, cache, y, logits)
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return logits

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == L
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, L)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    X = normalize(X_bytes)

    # split: last 20% for tuning
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:split], idx[split:]
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    params = init_params(rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    best_val, best_epoch, best_params = -1, 0, None
    t = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            batch_idx = order[s:s+BATCH]
            t += 1
            train_step(params, state, X_tr[batch_idx], y_tr[batch_idx], t)
        val_acc = accuracy(params, X_val, y_val)
        if val_acc > best_val + 1e-6:
            best_val, best_epoch = val_acc, epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # retrain on all data for best_epoch epochs
    params = init_params(rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s+BATCH]
            t += 1
            train_step(params, state, X[batch_idx], y[batch_idx], t)

    # save weights
    Wc, bc, Wf, bf = params
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<6i", magic, L, Ci, Co, k, Cl)
    body = (Wc.astype("<f4").tobytes() +
            bc.astype("<f4").tobytes() +
            Wf.astype("<f4").tobytes() +
            bf.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E4E31, int32 L,Ci,Co,k,Cl; float32 Wc[Co][Ci*k], bc[Co], Wf[Cl][Co], bf[Cl]. */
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
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int L = hd[1], Ci = hd[2], Co = hd[3], k = hd[4], Cl = hd[5];
    if (L != 64 || Ci != 1 || Co != 8 || k != 3 || Cl != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    size_t expected = 24 + 4L * ((size_t)Co * Ci * k + Co + (size_t)Cl * Co + Cl);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *Wc = (const float *)(hd + 6);
    const float *bc = Wc + Co * Ci * k;
    const float *Wf = bc + Co;
    const float *bf = Wf + Cl * Co;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_buf = malloc(L * Co * sizeof(float));
    float *pool_buf = malloc(Co * sizeof(float));
    float *logits = malloc(Cl * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != (uint32_t)L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, L); return 3; }

        // normalize and im2col on the fly
        // conv: for each position t, for each filter c, sum over di in 0..2
        for (int t = 0; t < L; t++) {
            for (int c = 0; c < Co; c++) {
                float sum = bc[c];
                for (int di = 0; di < k; di++) {
                    int src = t + di - 1; // pad=1
                    float val = 0.0f;
                    if (src >= 0 && src < L) val = (xi[src] - 127.5f) / 127.5f;
                    sum += val * Wc[c * (Ci * k) + di];
                }
                conv_buf[t * Co + c] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }
        // global max pooling
        for (int c = 0; c < Co; c++) {
            float mx = conv_buf[c];
            for (int t = 1; t < L; t++) {
                float v = conv_buf[t * Co + c];
                if (v > mx) mx = v;
            }
            pool_buf[c] = mx;
        }
        // linear
        for (int cl = 0; cl < Cl; cl++) {
            float sum = bf[cl];
            for (int c = 0; c < Co; c++) sum += pool_buf[c] * Wf[cl * Co + c];
            logits[cl] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < Cl; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```