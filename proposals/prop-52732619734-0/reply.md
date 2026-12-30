```hypothesis
Family: label-cnn1d (1D convolution + global average pooling + linear).
Why: The anomaly windows are 64-step temporal sequences; a tiny 1D CNN with kernel size 3 captures local spike/shift/frequency patterns that per-position logistic regression misses, while staying extremely small (≈50 weights) and fast (O(d·F·K) operations). The per-position z-scoring matches the data generation.
Failure signal: Dev accuracy ≤ label-linear (≈0.85) or inference cost > 2× label-linear.
```
```python
"""label-cnn1d: 1D CNN (8 filters, kernel=3) + global average pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x434E4E31, d, C, F, K
  float32 mean[d], std[d]
  float32 conv_w[F][1][K], conv_b[F]
  float32 lin_w[C][F], lin_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
F, K = 8, 3          # filters, kernel size
VAL_FRAC = 0.2       # last 20% for tuning split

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
    C = card["classes"]
    assert d == 64 and C == 2 and all(t == "ordinal" for t in card["input"]["types"])

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_n = int(n * VAL_FRAC)
    tr_n = n - val_n

    rng = np.random.default_rng(SEED)

    # per-position z-score on training portion
    mu = X[:tr_n].mean(axis=0).astype(np.float32)
    sd = X[:tr_n].std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = ((X - mu) / sd).astype(np.float32)          # (n, d)
    Xz = Xz[:, :, None]                              # (n, d, 1)

    # split
    Xtr, Xval = Xz[:tr_n], Xz[tr_n:]
    ytr, yval = y[:tr_n], y[tr_n:]

    # init
    conv_w = (rng.uniform(-1, 1, (F, 1, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w  = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, d, 1)
        B = x.shape[0]
        # conv with padding=1 (valid on padded)
        pad = np.pad(x, ((0,0),(1,1),(0,0)), mode='constant')
        out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, :, f] += pad[:, k:k+d, 0] * conv_w[f, 0, k]
        out += conv_b
        out = np.maximum(out, 0)                     # ReLU
        # global average pool
        pooled = out.mean(axis=1)                    # (B, F)
        logits = pooled @ lin_w.T + lin_b            # (B, C)
        return logits, out, pooled

    def loss_grad(logits, y):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        prob = exp / exp.sum(axis=1, keepdims=True)
        prob[np.arange(B), y] -= 1.0
        prob /= B
        return prob.astype(np.float32)

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(tr_n)
        for s in range(0, tr_n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xtr[idx], ytr[idx]
            logits, out, pooled = forward(xb)
            g = loss_grad(logits, yb)                # (B, C)
            # linear grads
            glin_w = g.T @ pooled + L2 * lin_w
            glin_b = g.sum(axis=0)
            # pool grads
            gpool = g @ lin_w                        # (B, F)
            # ReLU grads
            gout = gpool[:, None, :] * (out > 0)     # (B, d, F)
            # conv grads
            gconv_w = np.zeros_like(conv_w)
            gconv_b = gout.sum(axis=(0,1))
            pad = np.pad(xb, ((0,0),(1,1),(0,0)), mode='constant')
            for f in range(F):
                for k in range(K):
                    gconv_w[f, 0, k] = (pad[:, k:k+d, 0] * gout[:, :, f]).sum()
            gconv_w += L2 * conv_w
            grads = [gconv_w, gconv_b, glin_w, glin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        logits, _, _ = forward(Xval)
        pred = logits.argmax(axis=1)
        val_acc = (pred == yval).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # retrain on full training set with best epoch count (early stopping)
    # We simply continue training from best_params on full data for (best_epoch+1) epochs total.
    # To keep deterministic and simple, we just train on full data for best_epoch+1 epochs from scratch.
    # But we already have best_params; we can just use them if we trust early stopping.
    # However, the contract says "train on all of train" after choosing settings on tuning split.
    # So we re-run training on full data with the same hyperparameters for best_epoch+1 epochs.
    conv_w, conv_b, lin_w, lin_b = best_params
    params = [conv_w, conv_b, lin_w, lin_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    full_epochs = best_epoch + 1
    for epoch in range(full_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xz[idx], y[idx]
            logits, out, pooled = forward(xb)
            g = loss_grad(logits, yb)
            glin_w = g.T @ pooled + L2 * lin_w
            glin_b = g.sum(axis=0)
            gpool = g @ lin_w
            gout = gpool[:, None, :] * (out > 0)
            gconv_w = np.zeros_like(conv_w)
            gconv_b = gout.sum(axis=(0,1))
            pad = np.pad(xb, ((0,0),(1,1),(0,0)), mode='constant')
            for f in range(F):
                for k in range(K):
                    gconv_w[f, 0, k] = (pad[:, k:k+d, 0] * gout[:, :, f]).sum()
            gconv_w += L2 * conv_w
            grads = [gconv_w, gconv_b, glin_w, glin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<5i", magic, d, C, F, K)
    body = mu.tobytes() + sd.tobytes()
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    body += lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights layout (little-endian):
 *   int32 magic=0x434E4E31, d, C, F, K
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][1][K], conv_b[F]
 *   float32 lin_w[C][F], lin_b[C]
 */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inp = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            float v = xi[j];
            inp[j] = (v - mean[j]) / std[j];
        }
        // conv with padding=1 (valid on padded)
        // pad with zeros on both sides
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    float val = (idx >= 0 && idx < d) ? inp[idx] : 0.0f;
                    acc += val * conv_w[f * K + kk];
                }
                conv_out[j * F + f] = acc > 0 ? acc : 0.0f; // ReLU
            }
        }
        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pooled[f] = sum / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * lin_w[c * F + f];
            logits[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```