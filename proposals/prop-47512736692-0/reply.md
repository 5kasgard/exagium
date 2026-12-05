```hypothesis
We propose a polynomial logistic regression model (degree 2) that captures pairwise pixel interactions, which are important for digit recognition. Since optdigits features are ordinal pixel counts, quadratic terms can model curvature and interactions between pixels. This model is still a linear model in the expanded feature space, so inference remains fast (O(d^2) per sample) and deterministic. If dev accuracy does not exceed label-linear (0.9613), the added complexity is not justified.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on tuning split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    # Convert to numpy arrays
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    
    # All features are ordinal per card
    X_f = X.astype(np.float64)
    mean = X_f.mean(axis=0)
    std = X_f.std(axis=0)
    std[std == 0] = 1.0
    # Normalize
    Z = (X_f - mean) / std  # shape (n, d)
    
    # Build polynomial features up to degree 2: linear + quadratic + interactions
    num_poly = d + d*(d+1)//2
    Poly = np.empty((n, num_poly), dtype=np.float32)
    # Linear terms
    Poly[:, :d] = Z
    # Quadratic and interactions
    idx = d
    for i in range(d):
        for j in range(i, d):
            Poly[:, idx] = Z[:, i] * Z[:, j]
            idx += 1
    assert idx == num_poly
    
    # Initialize weights
    rng = np.random.default_rng(SEED)
    scale = math.sqrt(6.0 / num_poly)
    W = rng.uniform(-scale, scale, (num_poly, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    
    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    
    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            Z_batch = Poly[idx_batch]
            y_batch = y[idx_batch]
            # Forward
            logits = Z_batch @ W + b  # (batch, C)
            # Softmax
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of cross-entropy
            probs[np.arange(len(y_batch)), y_batch] -= 1.0
            grad = probs / len(y_batch)  # (batch, C)
            # Gradients for W and b
            grad_W = Z_batch.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            # Adam update
            t += 1
            # W
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            # b
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    
    # Write weights
    # Format: magic (int32), d (int32), C (int32), num_poly (int32),
    # mean[d] (float32), std[d] (float32), W[num_poly*C] (float32), b[C] (float32)
    magic = 0x504F4C32  # "POL2"
    out = struct.pack("<4i", magic, d, C, num_poly)
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], num_poly = hd[3];
    if (d <= 0 || C <= 0 || C > 256 || num_poly != d + d*(d+1)/2) {
        fprintf(stderr, "bad weights dimensions\n"); return 3;
    }
    long expected = 16L + 4L*d + 4L*d + 4L*num_poly*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *mean = (const float *)(wb + 16);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)num_poly * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            float val = (float)xi[j];
            float s = std[j];
            z[j] = (s != 0.0f) ? (val - mean[j]) / s : 0.0f;
        }
        // Initialize scores with bias
        for (int c = 0; c < C; c++) scores[c] = b[c];
        // Linear terms
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *wj = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * wj[c];
        }
        // Quadratic and interactions
        long base = d;
        for (int i = 0; i < d; i++) {
            float zi = z[i];
            for (int j = i; j < d; j++) {
                float zij = zi * z[j];
                const float *wij = W + (long)base * C;
                for (int c = 0; c < C; c++) scores[c] += zij * wij[c];
                base++;
            }
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```