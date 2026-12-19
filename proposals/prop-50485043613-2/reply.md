```hypothesis
Family: label-tdnn (Time Delay Neural Network). A tiny 1D CNN: per-position normalization, 8 filters of kernel 5, ReLU, global max-pool, linear to 2 classes. Captures local temporal patterns (spike, level shift, frequency change) that per-position linear models miss, with only ~200 parameters. If dev accuracy does not beat label-linear, the convolutional inductive bias is insufficient for this quantization/noise level.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
NUM_FILTERS = 8
KERNEL_SIZE = 5
LR = 1e-3
BATCH = 64
EPOCHS = 60
L2 = 1e-4
SEED = 1
EPS = 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization statistics (float64 for training)
    mean = X.mean(axis=0).astype(np.float64)
    std  = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float64) - mean) / std   # (n, d)

    # Initialize weights
    rng = np.random.default_rng(SEED)
    # Conv: (num_filters, kernel_size)
    Wc = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    bc = np.zeros(NUM_FILTERS, np.float32)
    # Dense: (num_filters, C)
    Wd = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    bd = np.zeros(C, np.float32)

    params = [Wc, bc, Wd, bd]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute indices for im2col (valid convolution, stride 1)
    out_len = d - KERNEL_SIZE + 1  # 60
    # For each output position, the input indices
    idx = np.arange(KERNEL_SIZE)[None, :] + np.arange(out_len)[:, None]  # (out_len, KERNEL_SIZE)

    def forward(Xb):
        # Xb: (batch, d) float32
        # Conv
        # im2col: (batch, out_len, KERNEL_SIZE)
        col = Xb[:, idx]                     # (batch, out_len, KERNEL_SIZE)
        # (batch, out_len, num_filters)
        conv = np.einsum('bij,fj->bif', col, Wc) + bc
        # ReLU
        h = np.maximum(conv, 0)
        # Global max pool over time
        pooled = h.max(axis=1)               # (batch, num_filters)
        # Dense
        logits = pooled @ Wd + bd            # (batch, C)
        return logits, (col, h, pooled)

    def backward(logits, yb, cache):
        col, h, pooled = cache
        batch = logits.shape[0]
        # Softmax gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        probs /= batch                        # (batch, C)
        # Dense grads
        gWd = pooled.T @ probs + L2 * Wd
        gbd = probs.sum(axis=0)
        # Back to pooled
        gpooled = probs @ Wd.T                # (batch, num_filters)
        # Max pool gradient: route to max positions
        gh = np.zeros_like(h)
        max_idx = h.argmax(axis=1)            # (batch, num_filters)
        for b in range(batch):
            for f in range(NUM_FILTERS):
                gh[b, max_idx[b, f], f] = gpooled[b, f]
        # ReLU gradient
        gh[h == 0] = 0
        # Conv gradient
        # gh: (batch, out_len, num_filters)
        # col: (batch, out_len, KERNEL_SIZE)
        gWc = np.einsum('bij,bif->fj', col, gh) + L2 * Wc
        gbc = gh.sum(axis=(0,1))
        return [gWc.astype(np.float32), gbc.astype(np.float32), gWd.astype(np.float32), gbd.astype(np.float32)]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            Xb = Xn[idx_batch].astype(np.float32)
            yb = y[idx_batch]
            logits, cache = forward(Xb)
            grads = backward(logits, yb, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Export weights (float32 little-endian)
    # Magic: 0x314E4454 ('TDN1' in little-endian bytes)
    magic = 0x314E4454
    out = struct.pack("<5I", magic, NUM_FILTERS, KERNEL_SIZE, d, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wd.astype("<f4").tobytes()
    out += bd.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x314E4454) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_filters = hd[1], kernel_size = hd[2], d = hd[3], C = hd[4];
    if (C != 2 || d != 64 || num_filters != 8 || kernel_size != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int out_len = d - kernel_size + 1; // 60
    size_t expected = 20
                    + 4*d + 4*d               // mean, std
                    + 4*num_filters*kernel_size // Wc
                    + 4*num_filters             // bc
                    + 4*num_filters*C           // Wd
                    + 4*C;                      // bd
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *Wc = ptr; ptr += num_filters * kernel_size;
    const float *bc = ptr; ptr += num_filters;
    const float *Wd = ptr; ptr += num_filters * C;
    const float *bd = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *col = malloc(out_len * kernel_size * sizeof(float));
    float *conv = malloc(out_len * num_filters * sizeof(float));
    float *pooled = malloc(num_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            col[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv (valid, stride 1)
        for (int f = 0; f < num_filters; f++) {
            const float *w = Wc + f * kernel_size;
            for (int p = 0; p < out_len; p++) {
                float sum = bc[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += col[p + kk] * w[kk];
                }
                conv[p * num_filters + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < num_filters; f++) {
            float mx = conv[f];
            for (int p = 1; p < out_len; p++) {
                float v = conv[p * num_filters + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = bd[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pooled[f] * Wd[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```