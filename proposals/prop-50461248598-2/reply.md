```hypothesis
Family: label-raw-mlp (small MLP on normalized raw bytes). 
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-byte model cannot capture jointly; a tiny hidden layer (32 ReLU units) adds non-linearity with only ~2k parameters. 
Failure: If dev accuracy does not exceed label-linear, or if inference instructions per item exceed label-linear by >20%.
```

```python
"""label-raw-mlp: MLP on normalized raw bytes for fixed-size byte-label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: input (d) -> z-score per position -> hidden (H=32, ReLU) -> output (C).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights file: magic 0x5241574D, d, H, C; float32 mean[d], std[d], W1[d*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5241574D  # "MRAW" in little-endian? Actually 0x5241574D = 'MRAW' as ASCII? Let's use 0x4D524157 for 'WARM'? We'll use 0x5241574D.

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    rng = np.random.default_rng(SEED)

    # Normalize per position
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    n, k = X.shape
    assert k == d

    # Initialize weights
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch, y_batch = X[idx], y[idx]

            # Forward
            h_pre = x_batch @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, y_batch)

            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h_pre <= 0] = 0
            grad_W1 = x_batch.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Header: magic, d, H, C (4 int32)
    header = struct.pack("<4i", MAGIC, d, H, C)
    # Floats: mean[d], std[d], W1[d*H], b1[H], W2[H*C], b2[C]
    floats = np.concatenate([
        mean.astype(np.float32),
        std.astype(np.float32),
        W1.ravel(),
        b1.ravel(),
        W2.ravel(),
        b2.ravel()
    ])
    out = header + floats.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-raw-mlp inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d from weights). Output: one byte class per record.
 * Weights format: magic 0x5241574D, int32 d, H, C; float32 mean[d], std[d], W1[d*H], b1[H], W2[H*C], b2[C]. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x5241574D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected floats count: mean[d] + std[d] + W1[d*H] + b1[H] + W2[H*C] + b2[C]
    long expected_floats = 2L*d + (long)d*H + H + (long)H*C + C;
    long expected_bytes = 16 + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes); return 3; }

    float *floats = (float *)(wbuf + 16);
    float *mean = floats; floats += d;
    float *std = floats; floats += d;
    float *W1 = floats; floats += (long)d * H;
    float *b1 = floats; floats += H;
    float *W2 = floats; floats += (long)H * C;
    float *b2 = floats;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_pre = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and compute hidden pre-activation
        for (int j = 0; j < H; j++) h_pre[j] = b1[j];
        for (int j = 0; j < d; j++) {
            float xn = (xi[j] - mean[j]) / std[j];
            const float *w = W1 + (long)j * H;
            for (int u = 0; u < H; u++) h_pre[u] += xn * w[u];
        }

        // ReLU
        for (int u = 0; u < H; u++) h[u] = h_pre[u] > 0.0f ? h_pre[u] : 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) logits[c] += hu * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h_pre); free(h); free(logits);
    free(wbuf); if (x) free(x);
    return 0;
}
```