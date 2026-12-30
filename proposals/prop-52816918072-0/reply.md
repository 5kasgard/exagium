```hypothesis
Family: tconv (tiny 1D CNN). 4 filters × kernel 5, ReLU, global max-pool, linear head. 
Captures local spike/shift/frequency patterns better than per-byte linear; ~1200 MACs/item. 
Fails if dev accuracy < 0.97 (too small) or weights not reproducible.
```
```python
import json, math, struct, sys
import numpy as np

N_FILTERS, K_SIZE, SEED = 4, 5, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 32, 200000, 50
MAGIC = 0x54434E31  # "1NCT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Normalize input to [-1, 1] roughly: byte 0..255 -> (x-127.5)/127.5
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    # Init weights
    W_conv = rng.normal(0, math.sqrt(2.0 / K_SIZE), (N_FILTERS, K_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]          # (B, 64)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            # Conv: (B, 60, 4)
            conv_out = np.zeros((B, 60, N_FILTERS), np.float32)
            for f in range(N_FILTERS):
                for k in range(K_SIZE):
                    conv_out[:, :, f] += x[:, k:k+60] * W_conv[f, k]
                conv_out[:, :, f] += b_conv[f]
            h = np.maximum(conv_out, 0)  # ReLU
            # Global max pool over time: (B, 4)
            pool_out = h.max(axis=1)
            # FC
            logits = pool_out @ W_fc + b_fc  # (B, 2)

            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, 2)

            # Backprop FC
            grad_W_fc = pool_out.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T  # (B, 4)

            # Backprop max pool: only max position gets gradient
            grad_h = np.zeros_like(h)
            for f in range(N_FILTERS):
                max_pos = h[:, :, f].argmax(axis=1)  # (B,)
                grad_h[np.arange(B), max_pos, f] = grad_pool[:, f]

            # Backprop ReLU
            grad_conv = grad_h * (conv_out > 0)

            # Backprop Conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(N_FILTERS):
                for k in range(K_SIZE):
                    grad_W_conv[f, k] = np.sum(grad_conv[:, :, f] * x[:, k:k+60]) + L2 * W_conv[f, k]
                grad_b_conv[f] = np.sum(grad_conv[:, :, f])

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, n_filters, k_size, C
    # Then conv_W [F, K], conv_b [F], fc_W [F, C], fc_b [C] all float32 little-endian
    header = struct.pack("<5i", MAGIC, d, N_FILTERS, K_SIZE, C)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    expected = 20 + N_FILTERS*K_SIZE*4 + N_FILTERS*4 + N_FILTERS*C*4 + C*4
    assert len(header) + len(body) == expected
    open(sys.argv[4], "wb").write(header + body)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + (long)F*K*4 + F*4 + (long)F*C*4 + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += F * K;
    const float *b_conv = p; p += F;
    const float *W_fc = p; p += F * C;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[60][4];
    float pool_out[4];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv + ReLU
        for (int t = 0; t < 60; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += xf[t + kk] * W_conv[f * K + kk];
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[0][f];
            for (int t = 1; t < 60; t++) if (conv_out[t][f] > m) m = conv_out[t][f];
            pool_out[f] = m;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```