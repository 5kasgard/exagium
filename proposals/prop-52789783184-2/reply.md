```hypothesis
Family: label-conv1d — a tiny 1D convolutional net with weight sharing across time.
Why: anomalies are local temporal patterns (spike, step, frequency change) that are translation-invariant.
A 1D conv with 8 filters of kernel 3, ReLU, global average pooling, and a linear head has ~100 parameters
vs 32k for label-linear, so it should generalize better on the 10% anomaly rate.
Failure: dev accuracy ≤ label-linear or inference cost per item ≥ label-linear.
```

```python
"""label-conv1d: 1D convolutional net for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(F=8, K=3, padding=same) → ReLU
→ GlobalAvgPool → Linear(C=2). Trained with Adam (lr=1e-3, L2=1e-4, batch=64)
on the first 80% of train.in, early-stopping on the last 20% (tune split),
then retrained on all train.in for the best epoch count. Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-3, 1e-4, 64, 200
F, K = 8, 3          # filters, kernel size
C = 2                # classes (from card)
PAD = K // 2         # same padding

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_n = n // 5                     # last 20%
    train_n = n - tune_n
    rng = np.random.default_rng(SEED)

    # per-position z-score on train split only
    mu = X[:train_n].mean(axis=0).astype(np.float32)
    sd = X[:train_n].std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # --- model parameters ---
    # conv: F filters, K weights each, 1 input channel
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # fc: F -> C
    Wf = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):          # x: (B, d)
        # conv1d same padding
        B = x.shape[0]
        xpad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')   # (B, d+2)
        # (B, d, K) @ (F, K)^T -> (B, d, F)
        h = np.einsum('bdk,fk->bdf', xpad[:, :d+K-1].reshape(B, d, K), Wc) + bc
        h = np.maximum(h, 0)                                 # ReLU
        h = h.mean(axis=1)                                   # GlobalAvgPool (B, F)
        logits = h @ Wf + bf                                 # (B, C)
        return logits, h

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B                                     # dL/dlogits

    best_acc, best_epoch, best_params = -1, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            g_logits = loss_grad(logits, yb)                 # (B, C)
            # fc grads
            g_Wf = h.T @ g_logits + L2 * Wf
            g_bf = g_logits.sum(axis=0)
            # backprop through pool (average)
            g_h = (g_logits @ Wf.T) / d                      # (B, F)
            # ReLU
            g_h[h == 0] = 0
            # conv grads
            xpad = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            g_Wc = np.einsum('bdk,bf->fk', xpad[:, :d+K-1].reshape(B, d, K), g_h) + L2 * Wc
            g_bc = g_h.sum(axis=0)
            grads = [g_Wc, g_bc, g_Wf, g_bf]
            t = epoch
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # tune accuracy
        logits_t, _ = forward(Xn[train_n:])
        pred = logits_t.argmax(axis=1)
        acc = (pred == y[train_n:]).mean()
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            best_params = [p.copy() for p in params]
    # retrain on all data for best_epoch epochs
    Wc, bc, Wf, bf = best_params
    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            g_logits = loss_grad(logits, yb)
            g_Wf = h.T @ g_logits + L2 * Wf
            g_bf = g_logits.sum(axis=0)
            g_h = (g_logits @ Wf.T) / d
            g_h[h == 0] = 0
            xpad = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            g_Wc = np.einsum('bdk,bf->fk', xpad[:, :d+K-1].reshape(B, d, K), g_h) + L2 * Wc
            g_bc = g_h.sum(axis=0)
            grads = [g_Wc, g_bc, g_Wf, g_bf]
            t = epoch
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    Wc, bc, Wf, bf = params
    # export: magic, d, F, K, C; float32 mu[d], sd[d], Wc[F][K], bc[F], Wf[F][C], bf[C]
    out = struct.pack("<5i", 0x434F4E56, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weight format (little-endian):
 *   int32 magic=0x434F4E56, d, F, K, C
 *   float32 mu[d], sd[d]
 *   float32 Wc[F][K], bc[F]
 *   float32 Wf[F][C], bf[C] */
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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || K != 3 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L*(d + d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + (long)F * K;
    const float *Wf = bc + F;
    const float *bf = Wf + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    int PAD = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize and conv1d same padding
        for (int f = 0; f < F; f++) {
            float acc = 0.0f;
            for (int t = 0; t < d; t++) {
                float sum = 0.0f;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? (xi[idx] - mu[idx]) / sd[idx] : 0.0f;
                    sum += val * Wc[(long)f * K + kk];
                }
                sum += bc[f];
                if (sum > 0) acc += sum;          // ReLU
            }
            h[f] = acc / d;                       // global average pooling
        }
        // linear
        for (int c = 0; c < C; c++) {
            float s = bf[c];
            for (int f = 0; f < F; f++) s += h[f] * Wf[(long)f * C + c];
            logits[c] = s;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```