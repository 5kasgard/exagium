```hypothesis
A tiny 1D CNN (16 filters, kernel 5, global max-pool, linear head) captures the local temporal signatures of spikes, level shifts, and frequency changes better than a linear model. With only ~130 parameters it should exceed 0.988 accuracy while staying well under 50k instructions/item. Failure: dev accuracy ≤ 0.988 or instruction count ≥ 51793.
```

```python
"""anocnn: tiny 1D CNN for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: input 64x1 -> conv1d(16 filters, kernel=5, padding=2) -> ReLU
-> global max pool over time (16) -> linear(2) -> logits.
Weights exported as float32: magic, d, C, F, K; conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 16, 5          # filters, kernel size
PAD = K // 2          # 2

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
    n, d = X.shape
    assert d == 64 and C == 2

    # fixed normalization: (x - 127.5) / 127.5 -> [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5   # (n, 64)

    rng = np.random.default_rng(SEED)
    # conv weights: [F, K], bias [F]
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # fc weights: [F, C], bias [C]
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, 64)
        B = xb.shape[0]
        # pad
        xp = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')   # (B, 68)
        # conv: (B, 64, F)
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += xp[:, k:k+d] * conv_w[f, k]
        conv_out += conv_b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool over time -> (B, F)
        pool = conv_out.max(axis=1)
        # linear
        logits = pool @ fc_w + fc_b
        return logits, pool, conv_out

    def backward(xb, pool, conv_out, glogits):
        # glogits: (B, C)
        B = xb.shape[0]
        # fc grads
        g_fc_w = pool.T @ glogits + L2 * fc_w
        g_fc_b = glogits.sum(axis=0)
        # pool grad
        g_pool = glogits @ fc_w.T   # (B, F)
        # max pool grad: route to max positions
        g_conv = np.zeros_like(conv_out)
        for b in range(B):
            for f in range(F):
                max_pos = np.argmax(conv_out[b, :, f])
                if conv_out[b, max_pos, f] > 0:   # ReLU was active
                    g_conv[b, max_pos, f] = g_pool[b, f]
        # conv grads
        xp = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')   # (B, 68)
        g_conv_w = np.zeros_like(conv_w)
        g_conv_b = g_conv.sum(axis=(0,1))
        for f in range(F):
            for k in range(K):
                g_conv_w[f, k] = (xp[:, k:k+d] * g_conv[:, :, f]).sum() + L2 * conv_w[f, k]
        return [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xf[idx], y[idx]
            logits, pool, conv_out = forward(xb)
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            glogits = probs / len(yb)
            grads = backward(xb, pool, conv_out, glogits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic "ANOC" = 0x434F4E41 little-endian
    magic = 0x434F4E41
    out = struct.pack("<5i", magic, d, C, F, K)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N
 * 1D CNN: 16 filters, kernel 5, padding 2, ReLU, global max pool, linear(2).
 * Weights layout (float32): magic, d, C, F, K; conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E41) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2], F = (int)hd[3], K = (int)hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += (long)F * K;
    const float *conv_b = p; p += F;
    const float *fc_w   = p; p += (long)F * C;
    const float *fc_b   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xp = malloc((d + 4) * sizeof(float));   // padded input
    float *conv_out = malloc((long)d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and pad (constant 0 == -1.0 after norm)
        for (int j = 0; j < d; j++) xp[2 + j] = (xi[j] - 127.5f) / 127.5f;
        xp[0] = xp[1] = xp[d+2] = xp[d+3] = -1.0f;

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += xp[t + kk] * w[kk];
                conv_out[(long)t * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fc_w[(long)f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```