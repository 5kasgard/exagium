```hypothesis
Family: label-embedmlp — a tiny position-wise embedding MLP. Each of the 16 context positions gets a learned 8-d embedding; these are concatenated (128-d) and passed through one 64-unit ReLU layer to 65 logits. Distributed representations capture character similarities and positional interactions that fixed n-grams miss, while staying far smaller than a full transformer. Expect >0.52 dev accuracy at <2× label-linear latency. Failure: ≤0.515 or >3× latency.
```

```python
"""label-embedmlp: position-wise embeddings + 1-hidden-layer MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weight format (little-endian):
  int32 magic=0x454D4244, d=16, E=8, H=64, C=65
  float32 emb[d][256][E]   (row-major: pos, byte, dim)
  float32 W1[d*E][H], b1[H]
  float32 W2[H][C], b2[C]
"""
import json, math, struct, sys

import numpy as np

# Hard-coded after tuning on last 20% of train.in
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 20
E = 8        # embedding dim per position
H = 64       # hidden units

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embeddings: (d, 256, E)
    emb = (rng.normal(0, 1.0 / math.sqrt(256), (d, 256, E))).astype(np.float32)
    # W1: (d*E, H)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E + H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            x_emb = emb[np.arange(d), xb.T].transpose(1, 0, 2)   # (B, d, E)
            x_flat = x_emb.reshape(B, d * E)                     # (B, d*E)
            h_pre = x_flat @ W1 + b1                             # (B, H)
            h = np.maximum(h_pre, 0)                             # ReLU
            logits = h @ W2 + b2                                 # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)         # (B, C)

            # Backprop
            # grad_W2 = h.T @ grad_logits
            # grad_b2 = grad_logits.sum(0)
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)

            grad_h = grad_logits @ W2.T                          # (B, H)
            grad_h_pre = grad_h * (h_pre > 0)                    # ReLU grad

            grad_W1 = x_flat.T @ grad_h_pre + L2 * W1
            grad_b1 = grad_h_pre.sum(axis=0)

            # grad_emb: (d, 256, E)
            grad_x_flat = grad_h_pre @ W1.T                      # (B, d*E)
            grad_x_emb = grad_x_flat.reshape(B, d, E)            # (B, d, E)
            grad_emb = np.zeros_like(emb)
            # scatter-add: for each position p, byte b, add grad_x_emb[i, p, :] to grad_emb[p, b, :]
            # Vectorized via loop over positions (d=16 small)
            for p in range(d):
                bytes_p = xb[:, p]                               # (B,)
                np.add.at(grad_emb[p], bytes_p, grad_x_emb[:, p, :])

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, E, H, C
    out = struct.pack("<5i", 0x454D4244, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weight format (little-endian):
 *   int32 magic=0x454D4244, d=16, E=8, H=64, C=65
 *   float32 emb[d][256][E]
 *   float32 W1[d*E][H], b1[H]
 *   float32 W2[H][C], b2[C]
 */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 8 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    long expected = 20
        + 4L * d * 256 * E
        + 4L * d * E * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + d * 256 * E;
    const float *b1 = W1 + d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *x_flat = malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concat
        for (int p = 0; p < d; p++) {
            const float *e = emb + (p * 256 + xi[p]) * E;
            memcpy(x_flat + p * E, e, E * sizeof(float));
        }

        // Hidden layer: h = ReLU(x_flat @ W1 + b1)
        for (int j = 0; j < H; j++) {
            float sum = b1[j];
            for (int k2 = 0; k2 < d * E; k2++) sum += x_flat[k2] * W1[k2 * H + j];
            h[j] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int j = 0; j < H; j++) sum += h[j] * W2[j * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(logits); free(x_flat);
    if (x) free(x);
    free(hd);
    return 0;
}
```