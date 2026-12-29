```hypothesis
A tiny 1D CNN (16 filters, kernel 5, ReLU, global max‑pool, linear) captures the local temporal signatures of spikes, level shifts and frequency changes in 64‑sample windows. With ~1.2k parameters it should exceed label‑linear accuracy while staying well under 10k instructions/item. Failure: dev accuracy < 0.98 or cost > 10000 insn/item.
```

```python
import json, struct, sys, math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

KERNEL_SIZE = 5
NUM_FILTERS = 16
SEED = 12345
LR = 1e-3
EPOCHS = 30
BATCH = 64
L2 = 1e-4

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    Xf = (X.astype(np.float32) - 128.0) / 128.0

    rng = np.random.default_rng(SEED)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    m_Wc = np.zeros_like(W_conv); v_Wc = np.zeros_like(W_conv)
    m_bc = np.zeros_like(b_conv); v_bc = np.zeros_like(b_conv)
    m_Wl = np.zeros_like(W_lin); v_Wl = np.zeros_like(W_lin)
    m_bl = np.zeros_like(b_lin); v_bl = np.zeros_like(b_lin)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    L = d - KERNEL_SIZE + 1

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for start in range(0, N, BATCH):
            idx = order[start:start+BATCH]
            x_batch = Xf[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            windows = sliding_window_view(x_batch, KERNEL_SIZE, axis=1)
            conv_out = np.einsum('blk,fk->blf', windows, W_conv) + b_conv
            relu_out = np.maximum(conv_out, 0)
            pool_out = np.max(relu_out, axis=1)
            max_idx = np.argmax(relu_out, axis=1)
            relu_mask = (conv_out > 0).astype(np.float32)

            logits = pool_out @ W_lin + b_lin
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs.copy()
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_W_lin = pool_out.T @ grad_logits
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T

            grad_relu = np.zeros((B, L, NUM_FILTERS), dtype=np.float32)
            for f in range(NUM_FILTERS):
                grad_relu[np.arange(B), max_idx[:, f], f] = grad_pool[:, f]
            grad_relu *= relu_mask

            grad_W_conv = np.einsum('blf,blk->fk', grad_relu, windows)
            grad_b_conv = grad_relu.sum(axis=(0,1))

            grad_W_conv += L2 * W_conv
            grad_W_lin += L2 * W_lin

            t += 1
            def adam(p, g, m, v):
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * (g * g)
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
            adam(W_conv, grad_W_conv, m_Wc, v_Wc)
            adam(b_conv, grad_b_conv, m_bc, v_bc)
            adam(W_lin, grad_W_lin, m_Wl, v_Wl)
            adam(b_lin, grad_b_lin, m_bl, v_bl)

    magic = 0x434E5631
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<IIIII", magic, d, C, NUM_FILTERS, KERNEL_SIZE))
        for f_idx in range(NUM_FILTERS):
            f.write(W_conv[f_idx].astype("<f4").tobytes())
            f.write(struct.pack("<f", b_conv[f_idx]))
        f.write(W_lin.astype("<f4").tobytes())
        f.write(b_lin.astype("<f4").tobytes())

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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], ks = hd[4];
    if (C != 2 || F <= 0 || ks <= 0 || ks > d) { fprintf(stderr, "bad params\n"); return 3; }
    long expected = 20 + (long)F * (ks * 4 + 4) + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 20);
    float *W_conv = ptr; ptr += (long)F * ks;
    float *b_conv = ptr; ptr += F;
    float *W_lin = ptr; ptr += (long)F * C;
    float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input_f = malloc(d * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) input_f[j] = (xi[j] - 128.0f) / 128.0f;

        int L = d - ks + 1;
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            const float *w = W_conv + f * ks;
            float b = b_conv[f];
            for (int p = 0; p < L; p++) {
                float sum = b;
                for (int kk = 0; kk < ks; kk++) sum += input_f[p + kk] * w[kk];
                if (sum < 0) sum = 0;
                if (sum > max_val) max_val = sum;
            }
            pool_out[f] = max_val;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_lin[f * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```