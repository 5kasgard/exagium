```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 5, valid conv + global max-pool, then 2-class dense) exploits local anomaly patterns (spike, level shift, frequency change) that a linear model misses. The model has ~200 parameters, trains in seconds, and runs in ~3k FLOPs/item. If dev accuracy does not beat label-linear, the anomalies are either not local or the linear per-position scaling already captures them.
```
```python
"""label-cnn1d: tiny 1D CNN for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, valid) -> ReLU -> GlobalMaxPool -> Dense(2).
Exports: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F,K], b_conv[F], W_dense[F,C], b_dense[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-5, 64, 30
F, K = 8, 5          # filters, kernel size
C = 2                # classes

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # weights
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    Wd = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bd = np.zeros(C, np.float32)
    params = [Wc, bc, Wd, bd]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):          # x: (B, d)
        # conv valid
        B = x.shape[0]
        L = d - K + 1
        conv = np.zeros((B, F, L), np.float32)
        for f in range(F):
            for k in range(K):
                conv[:, f, :] += x[:, k:k+L].reshape(B, 1, L) * Wc[f, k]
        conv += bc.reshape(1, F, 1)
        h = np.maximum(conv, 0)
        pool = h.max(axis=2)                     # (B, F)
        logits = pool @ Wd + bd                  # (B, C)
        return logits, pool, conv

    def backward(x, y, logits, pool, conv):
        B = x.shape[0]
        # softmax gradient
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        prob = exp / exp.sum(axis=1, keepdims=True)
        prob[np.arange(B), y] -= 1.0
        prob /= B                                 # dL/dlogits (B, C)

        # dense grad
        gWd = pool.T @ prob
        gbd = prob.sum(axis=0)
        gpool = prob @ Wd.T                       # (B, F)

        # pool grad (max-pool)
        gconv = np.zeros_like(conv)
        for b in range(B):
            for f in range(F):
                idx = np.argmax(conv[b, f])
                gconv[b, f, idx] = gpool[b, f]

        # ReLU grad
        gconv[conv <= 0] = 0

        # conv grad
        gWc = np.zeros_like(Wc)
        gbc = gconv.sum(axis=(0, 2))
        for f in range(F):
            for k in range(K):
                gWc[f, k] = np.sum(x[:, k:k+L].T * gconv[:, f, :])  # (L,B) * (B,L) -> sum
        return [gWc, gbc, gWd, gbd]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pool, conv = forward(xb)
            grads = backward(xb, yb, logits, pool, conv)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                # L2
                if i in (0, 2):   # Wc, Wd
                    p -= LR * L2 * p

    # pack weights
    magic = 0x434E4E31  # "CNN1"
    hdr = struct.pack("<5i", magic, d, F, K, C)
    blob = (mu.tobytes() + sd.tobytes() +
            Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes() +
            Wd.astype("<f4").tobytes() + bd.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + blob)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int L = d - K + 1;                    // 60
    size_t exp = 20 + (size_t)d*2*4 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + F * K;
    const float *Wd = bc + F;
    const float *bd = Wd + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv = malloc(F * L * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv valid + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = Wc + f * K;
            for (int l = 0; l < L; l++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) sum += xn[l + kk] * wf[kk];
                conv[f * L + l] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv[f * L];
            for (int l = 1; l < L; l++) if (conv[f * L + l] > m) m = conv[f * L + l];
            pool[f] = m;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = bd[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wd[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```