```hypothesis
Family: tinyconv1d - a minimal 1D CNN (8 filters × kernel 7, ReLU, global max-pool, linear) for anomaly detection on 64-sample quantized sinusoids. Why: anomalies are temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss; tiny learned filters capture these efficiently. Failure signal: dev accuracy < 0.970 (below label-linear's 0.9695) or >15k instructions/item (above featlog's 4433).
```

```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

N_FILTERS = 8
KERNEL_SIZE = 7
SEED = 42
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80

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
    assert d == 64

    rng = np.random.default_rng(SEED)
    Xf = (X.astype(np.float32) - 127.5f) / 127.5f

    F, K = N_FILTERS, KERNEL_SIZE
    out_L = d - K + 1
    W1 = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xf[idx], y[idx]
            x_win = sliding_window_view(xb, K, axis=1)           # (B, out_L, K)
            conv = np.einsum('bik,fk->bif', x_win, W1) + b1      # (B, out_L, F)
            h = np.maximum(conv, 0)
            feat = h.max(axis=1)                                 # (B, F)
            logits = feat @ W2 + b2                              # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            g = (probs / len(yb)).astype(np.float32)             # (B, C)

            grad_W2 = feat.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T                                        # (B, F)
            gh *= (h.max(axis=1, keepdims=True) == h)            # max-pool mask (B, out_L, F)
            # Note: max-pool gradient routes to all max positions; acceptable for ReLU+max
            grad_conv = gh                                       # (B, out_L, F)
            grad_W1 = np.einsum('bif,bik->fk', grad_conv, x_win) + L2 * W1
            grad_b1 = grad_conv.sum(axis=(0,1))

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x414E4F43  # 'ANOC'
    out = struct.pack("<4i", magic, F, K, C)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], K = hd[2], C = hd[3];
    if (F <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    const int d = 64;
    const int out_L = d - K + 1;
    long expected = 16 + 4L*(F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + F*K;
    const float *W2 = b1 + F;
    const float *b2 = W2 + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_buf = malloc(sizeof(float) * out_L * F);
    float *feat = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < out_L; t++) {
                float sum = b1[f];
                for (int kk = 0; kk < K; kk++) {
                    float xv = (xi[t+kk] - 127.5f) / 127.5f;
                    sum += xv * W1[f*K + kk];
                }
                float hv = sum > 0.0f ? sum : 0.0f;
                conv_buf[t*F + f] = hv;
                if (hv > maxv) maxv = hv;
            }
            feat[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) sum += feat[f] * W2[f*C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```