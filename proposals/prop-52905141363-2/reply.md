```hypothesis
Family: anomcnn (tiny 1D CNN with global max-pooling).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change). A small CNN with kernel 3 captures these efficiently; global max-pooling gives translation invariance and a fixed-size representation. Per-position z-scoring matches the data generation (stationary sinusoid with random phase). The model has ~150 params, so inference is ~2k FLOPs — far cheaper than label-linear's 32k lookup table — while modeling non-linear interactions.
Failure signal: Dev accuracy ≤ 0.9695 (label-linear) or inference cost > 10k instructions/item.
```

```python
"""anomcnn: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(H=8, K=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Deterministic (seed 1), single-thread, Adam lr=3e-3 L2=1e-4 batch=64 epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  int32 magic=0x414E4F43, d=64, H=8, C=2, K=3
  float mean[64], std[64]
  float conv_w[H*K], conv_b[H], linear_w[H*C], linear_b[C]"""
import json, math, struct, sys

import numpy as np

H, K, SEED = 8, 3, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
PAD = (K - 1) // 2
MAGIC = 0x414E4F43  # 'ANOC'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu.astype(np.float32)) / sd.astype(np.float32))  # (n, d)

    # init weights
    W_conv = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    W_lin = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_lin = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # precompute unfolded input for convolution: (n, d, K)
    X_unfold = np.zeros((n, d, K), np.float32)
    for k in range(K):
        pos = k - PAD
        if pos < 0:
            X_unfold[:, :, k] = np.pad(Xn[:, :d+pos], ((0,0), (-pos,0)), mode='constant')
        elif pos > 0:
            X_unfold[:, :, k] = np.pad(Xn[:, pos:], ((0,0), (0,pos)), mode='constant')
        else:
            X_unfold[:, :, k] = Xn

    def forward(idx):
        xu = X_unfold[idx]                 # (B, d, K)
        conv = xu @ W_conv + b_conv        # (B, d, H)
        h = np.maximum(conv, 0)            # ReLU
        pool = h.max(axis=1)               # (B, H)
        logits = pool @ W_lin + b_lin      # (B, 2)
        return xu, conv, h, pool, logits

    def loss_grad(logits, yy):
        # softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xu, conv, h, pool, logits = forward(idx)
            g_logits = loss_grad(logits, y[idx])

            # linear grad
            g_W_lin = pool.T @ g_logits + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)

            # pool grad (max-pooling: route gradient to argmax positions)
            g_pool = g_logits @ W_lin.T                    # (B, H)
            g_h = np.zeros_like(h)
            # for each sample and filter, find max positions (first max wins)
            for b in range(len(idx)):
                for u in range(H):
                    pos = np.argmax(h[b, :, u])
                    g_h[b, pos, u] = g_pool[b, u]

            # ReLU grad
            g_conv = g_h * (conv > 0)

            # conv grad
            g_W_conv = np.zeros_like(W_conv)
            for k in range(K):
                g_W_conv[k] = (xu[:, :, k].T @ g_conv[:, :, k]).sum(axis=0)  # (H,)
            g_W_conv += L2 * W_conv
            g_b_conv = g_conv.sum(axis=(0,1))

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, H, 2, K)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anomcnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F43) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || H != 8 || C != 2 || K != 3) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20 + (size_t)d*2*4 + (size_t)H*K*4 + (size_t)H*4 + (size_t)H*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *Wc   = std  + d;
    const float *bc   = Wc   + H*K;
    const float *Wl   = bc   + H;
    const float *bl   = Wl   + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], conv[64][8], pool[8], logits[2];
    const int PAD = 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++)
            xn[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        for (int u = 0; u < H; u++) {
            float bu = bc[u];
            for (int j = 0; j < d; j++) {
                float acc = bu;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    if (idx >= 0 && idx < d)
                        acc += xn[idx] * Wc[kk*H + u];
                }
                conv[j][u] = acc > 0 ? acc : 0;
            }
        }

        // global max pooling
        for (int u = 0; u < H; u++) {
            float m = conv[0][u];
            for (int j = 1; j < d; j++)
                if (conv[j][u] > m) m = conv[j][u];
            pool[u] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int u = 0; u < H; u++)
                acc += pool[u] * Wl[u*C + c];
            logits[c] = acc;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```