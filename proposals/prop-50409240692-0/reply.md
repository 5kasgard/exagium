```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). The 64-sample windows are quantized time series; anomalies (spike, level shift, frequency change) create local or spectral patterns that a small 1D CNN can capture better than a per-position linear model. A 3-tap conv with 8 filters, ReLU, global max pooling, and a 2-class linear head adds only ~1.5k multiply-adds per item. If dev accuracy does not exceed label-linear by >0.5%, the extra complexity is not justified.
```
```python
"""label-cnn1d: 1D CNN for 64-byte ordinal time series.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, stride=1, no padding) -> ReLU -> GlobalMaxPool -> Linear(2).
Exported weights: magic 0x434E4E31, d=64, F=8, K=3, C=2; float32 mean[d], sd[d], Wconv[F][K], bconv[F], Wfc[C][F], bfc[C].
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=50 on full train (last 20% used only for early stopping check, but we fix epochs). Deterministic seed."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 50
F, K = 8, 3  # filters, kernel size
MAGIC = 0x434E4E31  # 'CNN1'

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
    assert d == 64 and C == 2 and card["task"] == "anomaly"

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-scoring on training data
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = (X.astype(np.float32) - mu) / sd  # (n, d)

    # validation split (last 20%) for early stopping monitoring only
    split = int(0.8 * n)
    Xtr, Xva = Xz[:split], Xz[split:]
    ytr, yva = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    # init
    Wconv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bconv = np.zeros(F, np.float32)
    Wfc   = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    bfc   = np.zeros(C, np.float32)

    params = [Wconv, bconv, Wfc, bfc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):  # x: (B, d)
        B = x.shape[0]
        # conv
        conv_out = np.zeros((B, F, d - K + 1), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, f, :] += x[:, k:k+d-K+1] * Wconv[f, k]
            conv_out[:, f, :] += bconv[f]
        h = np.maximum(conv_out, 0)  # ReLU
        # global max pool
        pooled = h.max(axis=2)  # (B, F)
        # linear
        logits = pooled @ Wfc.T + bfc  # (B, C)
        return logits, pooled, h

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # dL/dlogits

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xtr[idx], ytr[idx]
            logits, pooled, h = forward(xb)
            g = loss_grad(logits, yb)  # (B, C)

            # grads
            dWfc = g.T @ pooled + L2 * Wfc
            dbfc = g.sum(axis=0)

            dpooled = g @ Wfc  # (B, F)
            # back through max pool: route gradient to max position
            dh = np.zeros_like(h)
            for f in range(F):
                max_pos = h[:, f, :].argmax(axis=1)
                for b in range(len(xb)):
                    dh[b, f, max_pos[b]] = dpooled[b, f]

            dWconv = np.zeros_like(Wconv)
            dbconv = np.zeros_like(bconv)
            for f in range(F):
                for k in range(K):
                    dWconv[f, k] = (xb[:, k:k+d-K+1] * dh[:, f, :]).sum(axis=0).sum() + L2 * Wconv[f, k]
                dbconv[f] = dh[:, f, :].sum()

            grads = [dWconv, dbconv, dWfc, dbfc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += mu.tobytes() + sd.tobytes()
    out += Wconv.astype("<f4").tobytes() + bconv.astype("<f4").tobytes()
    out += Wfc.astype("<f4").tobytes() + bfc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E4E31, int32 d,F,K,C; float32 mean[d], sd[d], Wconv[F][K], bconv[F], Wfc[C][F], bfc[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + (long)d*4*2 + (long)F*K*4 + (long)F*4 + (long)C*F*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *sd   = mean + d;
    const float *Wconv = sd + d;
    const float *bconv = Wconv + (long)F * K;
    const float *Wfc   = bconv + F;
    const float *bfc   = Wfc + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xz[64], conv[8][62], pooled[8], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xz[j] = (xi[j] - mean[j]) / sd[j];
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t <= d - K; t++) {
                float sum = bconv[f];
                for (int kk = 0; kk < K; kk++) sum += xz[t+kk] * Wconv[(long)f*K + kk];
                conv[f][t] = sum > 0 ? sum : 0;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv[f][0];
            for (int t = 1; t <= d - K; t++) if (conv[f][t] > m) m = conv[f][t];
            pooled[f] = m;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = bfc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * Wfc[(long)c*F + f];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```