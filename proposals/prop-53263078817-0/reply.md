```hypothesis
Family: cnn1d_norm. A 1D CNN on per-position z-scored bytes captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses. The model: per-position normalization (learned on train), 1D convolution (32 filters, kernel 5, ReLU), global max pooling, linear to 2 classes. This should beat label-linear (0.9695) and approach the 0.9880 frontier at moderate cost. Failure: dev accuracy ≤ 0.970.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
F, K = 32, 5          # filters, kernel size
PAD = (K - 1) // 2    # keep length 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k, pad):            # x: (N, L), -> (N, L, k)
    N, L = x.shape
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, k, axis=1)  # (N, L, k)
    return cols

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]; d = X.shape[1]          # d=64
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32); sd[sd==0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd        # (N, 64)

    # parameters
    Wc = (rng.uniform(-1,1,(F,K))*math.sqrt(6.0/K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1,1,(F,C))*math.sqrt(6.0/F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [Wc, bc, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / Xn.shape[0]))):
        order = rng.permutation(Xn.shape[0])
        for s in range(0, Xn.shape[0], BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]                   # (B, 64)
            yy = y[idx]

            # forward
            col = im2col(x, K, PAD)       # (B, 64, K)
            conv = np.einsum('blk,fk->blf', col, Wc) + bc   # (B, 64, F)
            h = np.maximum(conv, 0)
            pool = h.max(axis=1)          # (B, F)
            logits = pool @ W2 + b2       # (B, C)

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            prob = exp / exp.sum(axis=1, keepdims=True)
            prob[np.arange(len(yy)), yy] -= 1.0
            grad_logits = prob / len(yy)                   # (B, C)

            # backprop
            grad_W2 = pool.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W2.T                 # (B, F)
            grad_h = np.zeros_like(h)
            # max pooling gradient: route to max positions
            max_pos = h.argmax(axis=1)                     # (B, F)
            for b in range(len(yy)):
                for f in range(F):
                    grad_h[b, max_pos[b, f], f] = grad_pool[b, f]
            grad_h[h == 0] = 0                             # ReLU
            # conv gradient
            grad_Wc = np.einsum('blk,blf->fk', col, grad_h) + L2 * Wc
            grad_bc = grad_h.sum(axis=(0,1))
            grads = [grad_Wc, grad_bc, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # pack weights: magic, d, F, K, C; mu[d], sd[d]; Wc[F*K], bc[F]; W2[F*C], b2[C]
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* cnn1d_norm: 1D CNN on per-position z-scored bytes.
 * ./infer weights.bin in.rec N
 * weights: magic(4), d, F, K, C; mu[d], sd[d]; Wc[F*K], bc[F]; W2[F*C], b2[C] (all float32) */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int pad = (K-1)/2;
    long expected = 20L + 4L*(2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + (long)F * K;
    const float *W2 = bc + F;
    const float *b2 = W2 + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d with padding, ReLU
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) acc += xnorm[idx] * Wc[(long)f * K + kk];
                }
                conv[(long)j * F + f] = acc > 0 ? acc : 0;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float m = conv[f];
            for (int j = 1; j < d; j++) {
                float v = conv[(long)j * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W2[(long)f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```