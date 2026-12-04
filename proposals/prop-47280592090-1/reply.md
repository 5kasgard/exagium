```hypothesis
Family: label-embedmlp2. A two-hidden-layer MLP with per-position byte embeddings (E=48) and hidden sizes 256, 128. Embeddings compress the 256-category one-hot inputs, enabling larger hidden layers without overfitting. The model captures positional information via separate embeddings per position and non-linear feature interactions. On this character-level next-char task, it should surpass Kneser-Ney's 0.5157 dev accuracy by learning distributed context representations. If dev accuracy stays below 0.50, the hypothesis fails.
```

```python
import json, math, struct, sys, os
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 48          # embedding dimension per position
H1 = 256        # first hidden layer size
H2 = 128        # second hidden layer size
SEED = 1
LR = 3e-4
L2 = 1e-5
BATCH = 64
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    # Read all training data
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    n = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)  # shape (n,)
    
    rng = np.random.default_rng(SEED)
    
    # Initialize parameters
    # Embeddings: 16 x 256 x E
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # W1: (d*E) x H1
    W1 = (rng.normal(0, math.sqrt(2.0 / (d*E)), (d*E, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # W2: H1 x H2
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # W3: H2 x C
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    
    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    
    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]  # (B, d)
            y_batch = y[idx]  # (B,)
            B = len(idx)
            
            # Forward
            emb_batch = np.stack([emb[j, x_batch[:, j]] for j in range(d)], axis=1)  # (B, d, E)
            flat = emb_batch.reshape(B, d*E)  # (B, d*E)
            h1 = flat @ W1 + b1
            h1_relu = np.maximum(h1, 0)
            h2 = h1_relu @ W2 + b2
            h2_relu = np.maximum(h2, 0)
            logits = h2_relu @ W3 + b3  # (B, C)
            
            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B
            
            # Backprop
            grad_h2_relu = grad_logits @ W3.T
            grad_h2 = grad_h2_relu * (h2 > 0)
            grad_h1_relu = grad_h2 @ W2.T
            grad_h1 = grad_h1_relu * (h1 > 0)
            grad_flat = grad_h1 @ W1.T
            
            # Gradients for params
            grad_W3 = h2_relu.T @ grad_logits
            grad_b3 = grad_logits.sum(axis=0)
            grad_W2 = h1_relu.T @ grad_h2
            grad_b2 = grad_h2.sum(axis=0)
            grad_W1 = flat.T @ grad_h1
            grad_b1 = grad_h1.sum(axis=0)
            
            grad_emb_batch = grad_flat.reshape(B, d, E)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], x_batch[:, j], grad_emb_batch[:, j])
            
            # L2 regularization
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2
            grad_W3 += L2 * W3
            grad_emb += L2 * emb
            
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Write weights.bin
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<6i", magic, d, E, H1, H2, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 24
        + 4L * d * 256 * E
        + 4L * d * E * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, E * sizeof(float));
        }
        
        for (int c = 0; c < H1; c++) {
            float sum = b1[c];
            for (int r = 0; r < d * E; r++) {
                sum += emb_concat[r] * W1[(long)r * H1 + c];
            }
            h1[c] = sum > 0.0f ? sum : 0.0f;
        }
        
        for (int c = 0; c < H2; c++) {
            float sum = b2[c];
            for (int r = 0; r < H1; r++) {
                sum += h1[r] * W2[(long)r * H2 + c];
            }
            h2[c] = sum > 0.0f ? sum : 0.0f;
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int r = 0; r < H2; r++) {
                sum += h2[r] * W3[(long)r * C + c];
            }
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    
    free(emb_concat);
    free(h1);
    free(h2);
    free(logits);
    return 0;
}
```