```hypothesis
Family: label-srnn (simple recurrent neural network with shared embeddings).
Why: Character-level language modeling benefits from sequential processing with parameter sharing across positions; a small RNN captures variable-order dependencies like Kneser-Ney but with distributed representations that generalize better on short contexts.
Failure signal: Dev accuracy ≤ 0.5157 or CPU cost ≥ label-kn's 131k Ir/item.
```

```python
"""label-srnn: Simple RNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 16-step Elman RNN, shared byte embeddings (256xH), tanh recurrence, linear output.
Hyperparameters fixed: H=64, lr=1e-3, L2=1e-4, batch=64, epochs=20.
Weights format: magic 0x53524E4E, d=16, H, C=65; then float32 arrays:
  E[256*H], Whh[H*H], bh[H], Who[H*C], bo[C] (all row-major)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
H = 64
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
MAGIC = 0x53524E4E  # 'SRNN'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, targets):
    # logits: (B, C), targets: (B,) int
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    grad = probs.copy()
    grad[np.arange(B), targets] -= 1.0
    grad /= B
    return grad, probs

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    # Load data
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    N = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(N, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x H
    E = (rng.normal(0, 1/math.sqrt(H), (256, H))).astype(np.float32)
    # Recurrent: H x H
    Whh = (rng.normal(0, 1/math.sqrt(H), (H, H))).astype(np.float32)
    bh = np.zeros(H, np.float32)
    # Output: H x C
    Who = (rng.normal(0, 1/math.sqrt(H), (H, C))).astype(np.float32)
    bo = np.zeros(C, np.float32)

    params = [E, Whh, bh, Who, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    idx_all = np.arange(N)
    for epoch in range(EPOCHS):
        rng.shuffle(idx_all)
        for start in range(0, N, BATCH):
            idx = idx_all[start:start+BATCH]
            B = len(idx)
            xb = X[idx]  # (B, 16)
            yb = y[idx]

            # Forward pass: store hidden states for BPTT
            h = np.zeros((B, 16+1, H), np.float32)  # h[:,0] = 0
            for step in range(16):
                emb = E[xb[:, step]]  # (B, H)
                pre = emb + h[:, step] @ Whh + bh
                h[:, step+1] = np.tanh(pre, dtype=np.float32)

            logits = h[:, 16] @ Who + bo  # (B, C)
            grad_logits, _ = softmax_cross_entropy_grad(logits, yb)

            # Backward pass
            grad_Who = h[:, 16].T @ grad_logits  # (H, C)
            grad_bo = grad_logits.sum(axis=0)
            grad_h = grad_logits @ Who.T  # (B, H)

            grad_Whh = np.zeros_like(Whh)
            grad_bh = np.zeros_like(bh)
            grad_E = np.zeros_like(E)

            for step in reversed(range(16)):
                # tanh derivative
                dh = grad_h * (1 - h[:, step+1]**2)  # (B, H)
                grad_bh += dh.sum(axis=0)
                grad_Whh += h[:, step].T @ dh
                grad_E_step = dh  # (B, H)
                # Accumulate embedding gradients
                np.add.at(grad_E, xb[:, step], grad_E_step)
                # Propagate to previous hidden
                grad_h = dh @ Whh.T

            # Add L2 regularization gradients
            grad_E += L2 * E
            grad_Whh += L2 * Whh
            grad_Who += L2 * Who

            grads = [grad_E, grad_Whh, grad_bh, grad_Who, grad_bo]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += E.astype("<f4").tobytes()
    out += Whh.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Who.astype("<f4").tobytes()
    out += bo.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-srnn inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x53524E4E, d=16, H, C=65
 *   float32 E[256*H], Whh[H*H], bh[H], Who[H*C], bo[C] (row-major) */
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
    if (nw < 16 || hd[0] != 0x53524E4E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (256L*H + (long)H*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *E = p; p += 256*H;
    const float *Whh = p; p += H*H;
    const float *bh = p; p += H;
    const float *Who = p; p += H*C;
    const float *bo = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *h_new = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, sizeof(float)*H);
        for (int step = 0; step < 16; step++) {
            const float *emb = E + xi[step] * H;
            for (int j = 0; j < H; j++) {
                float sum = emb[j] + bh[j];
                for (int k = 0; k < H; k++) sum += h[k] * Whh[k*H + j];
                h_new[j] = tanhf(sum);
            }
            float *tmp = h; h = h_new; h_new = tmp;
        }
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Who[j*C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```