```hypothesis
Family: label-1dcnn (1D convolutional network with global max pooling).
Why: The anomaly task involves temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows. A small 1D CNN can learn local motifs (e.g., sudden changes, periodicity shifts) and is more expressive than a linear model while staying extremely lightweight (≈2k parameters). Global max pooling makes it translation-invariant to anomaly position.
Failure signal: If dev accuracy ≤ label-linear (≈0.95) or inference cost exceeds 2× label-linear, the CNN overhead isn't justified.
```

```python
"""label-1dcnn: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64) -> Conv1D(F=16, K=5, stride=1, no pad) -> ReLU -> GlobalMaxPool -> Linear(2).
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=100, seed=1. Deterministic, single-threaded.
Weights format (little-endian):
  int32 magic=0x434E4431, d=64, F=16, K=5, C=2
  float32 conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 100
F, K = 16, 5  # filters, kernel size
C = 2
rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    # x: uint8 (N, 64) -> float32 (N, 64) in [-1, 1]
    return (x.astype(np.float32) - 127.5) / 127.5

def sliding_window(x, K):
    # x: (N, L) -> (N, L-K+1, K)
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(x, K, axis=1)

def init_params():
    # He initialization for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), size=(C, F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    return conv_w, conv_b, lin_w, lin_b

def forward(x, conv_w, conv_b, lin_w, lin_b):
    # x: (B, 64)
    win = sliding_window(x, K)                 # (B, L_out, K)
    B, L_out, _ = win.shape
    win_flat = win.reshape(-1, K)              # (B*L_out, K)
    conv = win_flat @ conv_w.T + conv_b        # (B*L_out, F)
    relu = np.maximum(conv, 0)
    relu = relu.reshape(B, L_out, F)
    pool = relu.max(axis=1)                    # (B, F)
    scores = pool @ lin_w.T + lin_b            # (B, C)
    return scores, pool, relu, win

def loss_grad(scores, y):
    # scores: (B, C), y: (B,)
    B = scores.shape[0]
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)      # d_scores

def backward(d_scores, pool, relu, win, conv_w, lin_w):
    B, L_out, F = relu.shape
    _, K = win.shape[1], win.shape[2]
    # Linear grads
    d_lin_w = d_scores.T @ pool                # (C, F)
    d_lin_b = d_scores.sum(axis=0)             # (C,)
    d_pool = d_scores @ lin_w                  # (B, F)
    # Pooling grad (max)
    d_relu = np.zeros_like(relu)
    for b in range(B):
        for f in range(F):
            idx = np.argmax(relu[b, :, f])
            d_relu[b, idx, f] = d_pool[b, f]
    # ReLU grad
    d_conv = d_relu * (relu > 0)               # (B, L_out, F)
    d_conv_flat = d_conv.reshape(-1, F)        # (B*L_out, F)
    win_flat = win.reshape(-1, K)              # (B*L_out, K)
    d_conv_w = d_conv_flat.T @ win_flat        # (F, K)
    d_conv_b = d_conv_flat.sum(axis=0)         # (F,)
    return d_conv_w, d_conv_b, d_lin_w, d_lin_b

def train_epoch(X, y, params, state, t):
    conv_w, conv_b, lin_w, lin_b = params
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        scores, pool, relu, win = forward(xb, conv_w, conv_b, lin_w, lin_b)
        d_scores = loss_grad(scores, yb)
        d_conv_w, d_conv_b, d_lin_w, d_lin_b = backward(d_scores, pool, relu, win, conv_w, lin_w)
        # L2
        d_conv_w += L2 * conv_w
        d_lin_w += L2 * lin_w
        grads = [d_conv_w, d_conv_b, d_lin_w, d_lin_b]
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return t

def accuracy(X, y, params):
    conv_w, conv_b, lin_w, lin_b = params
    scores, _, _, _ = forward(X, conv_w, conv_b, lin_w, lin_b)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    X_tr = normalize(X_tr)
    X_val = normalize(X_val)
    X_all = normalize(X)

    params = init_params()
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        t = train_epoch(X_tr, y_tr, params, state, t)
    # Retrain on all data with same epochs (deterministic)
    params = init_params()
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        t = train_epoch(X_all, y, params, state, t)

    conv_w, conv_b, lin_w, lin_b = params
    # Write weights
    magic = 0x434E4431  # "CND1"
    hdr = struct.pack("<5i", magic, d, F, K, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-1dcnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "bad arch params\n"); return 3; }
    long expected = 20L + 4L * ((long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *lin_w  = p; p += C * F;
    const float *lin_b  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        int L_out = d - K + 1;
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < L_out; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) sum += in_f[t + kk] * conv_w[f * K + kk];
                float v = sum > 0 ? sum : 0;
                if (v > maxv) maxv = v;
            }
            pool[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < F; f++) s += pool[f] * lin_w[c * F + f];
            scores[c] = s;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```