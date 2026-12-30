```hypothesis
The label-cnn1d family uses a tiny 1D convolution (8 filters, kernel 3) to capture local temporal patterns (spikes, level shifts, frequency changes) that a per-sample linear model misses. It adds only ~1.5k multiply-adds per item (64×8×3) and a small weight file. If dev accuracy does not exceed label-linear by ≥0.5 pp, the extra complexity is not justified.
```
```python
"""label-cnn1d: 1D CNN with 8 filters (kernel 3, zero-padded) + global max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

K = 8                 # number of conv filters
KERNEL = 3            # kernel size (odd)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31    # 'CNN1'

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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # parameters
    Wc = (rng.uniform(-1, 1, (K, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(K, np.float32)
    Wl = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    bl = np.zeros(C, np.float32)
    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    pad = KERNEL // 2
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]                               # (b, d)
            yy = y[idx]

            # forward
            zp = np.pad(z, ((0,0),(pad,pad)), mode='constant')  # (b, d+2)
            conv = (zp[:, :-2] * Wc[:,0] + zp[:, 1:-1] * Wc[:,1] + zp[:, 2:] * Wc[:,2]) + bc  # (b, d, K)
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)                  # (b, K)
            logits = pool @ Wl + bl                  # (b, C)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = (probs / len(yy)).astype(np.float32)

            # backward
            dWl = pool.T @ dlogits + L2 * Wl
            dbl = dlogits.sum(axis=0)
            dpool = dlogits @ Wl.T                   # (b, K)
            # max-pool gradient: route to argmax positions
            argmax = relu.argmax(axis=1)             # (b, K)
            drelu = np.zeros_like(relu)
            for b in range(len(yy)):
                for k in range(K):
                    drelu[b, argmax[b, k], k] = dpool[b, k]
            dconv = drelu * (conv > 0)
            # conv gradients
            dWc = np.zeros_like(Wc)
            dWc[:,0] = (dconv * zp[:, :-2]).sum(axis=(0,1))
            dWc[:,1] = (dconv * zp[:, 1:-1]).sum(axis=(0,1))
            dWc[:,2] = (dconv * zp[:, 2:]).sum(axis=(0,1))
            dWc += L2 * Wc
            dbc = dconv.sum(axis=(0,1))

            grads = [dWc, dbc, dWl, dbl]
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                t += 1
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, K, C; float32 mu[d], sd[d], Wc[K][3], bc[K], Wl[K][C], bl[C]
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0/1). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K <= 0 || C != 2) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t expected = 16 + (size_t)d*4*2 + (size_t)K*3*4 + (size_t)K*4 + (size_t)K*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + K*3;
    const float *Wl = bc + K;
    const float *bl = Wl + K*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];
        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = bc[f];
                if (t > 0)     sum += z[t-1] * Wc[f*3 + 0];
                sum += z[t] * Wc[f*3 + 1];
                if (t+1 < d)   sum += z[t+1] * Wc[f*3 + 2];
                if (sum > 0 && sum > maxv) maxv = sum;
            }
            pool[f] = maxv;
        }
        for (int c = 0; c < C; c++) {
            float s = bl[c];
            for (int f = 0; f < K; f++) s += pool[f] * Wl[f*C + c];
            logits[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```