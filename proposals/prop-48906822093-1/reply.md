```hypothesis
Family: label-embedmlp — shared character embeddings + positional embeddings + 2-layer MLP.
Why: Character-level LMs benefit from distributed representations (similar chars share embedding geometry) and position-aware context mixing, which n-grams capture only via sparse counts. A small MLP on dense embeddings generalizes better on 24k sequences than high-order Kneser-Ney.
Failure signal: Dev accuracy ≤ 0.5157 (Kneser-Ney) or inference > 5000 Ir/item.
```

```python
"""label-embedmlp: Shared character embeddings + positional embeddings + 2-layer MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hardcoded hyperparams (tuned on tuning split)
D = 48          # embedding dimension
H = 128         # hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 1200000  # max samples to see (~50 epochs on 24k)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    # Build byte -> class index mapping
    class_chars = card["class_chars"]
    byte_to_class = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx
    # Unknown bytes map to 0 (newline) - shouldn't happen in tinyshakespeare
    byte_to_class[byte_to_class == -1] = 0
    
    # Load data
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    N = len(X_recs)
    assert len(y_recs) == N
    context_len = card["input"]["bytes"]  # 16
    C = card["classes"]  # 65
    
    # Convert to class indices
    X = np.zeros((N, context_len), dtype=np.int32)
    for i, rec in enumerate(X_recs):
        assert len(rec) == context_len
        X[i] = byte_to_class[np.frombuffer(rec, dtype=np.uint8)]
    y = np.zeros(N, dtype=np.int64)
    for i, rec in enumerate(y_recs):
        assert len(rec) == 1
        y[i] = byte_to_class[rec[0]]
    
    # Shuffle with fixed seed for reproducibility
    rng = np.random.default_rng(SEED)
    order = rng.permutation(N)
    X = X[order]
    y = y[order]
    
    # Initialize parameters
    # Token embeddings: (C, D)
    # Positional embeddings: (context_len, D)
    # W1: (context_len * D, H)
    # b1: (H,)
    # W2: (H, C)
    # b2: (C,)
    tok_emb = rng.uniform(-1, 1, (C, D)).astype(np.float32) * math.sqrt(6.0 / (C + D))
    pos_emb = rng.uniform(-1, 1, (context_len, D)).astype(np.float32) * math.sqrt(6.0 / (context_len + D))
    W1 = rng.uniform(-1, 1, (context_len * D, H)).astype(np.float32) * math.sqrt(6.0 / (context_len * D))
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, dtype=np.float32)
    
    params = [tok_emb, pos_emb, W1, b1, W2, b2]
    
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    
    def forward_batch(X_batch):
        B = X_batch.shape[0]
        inp = np.empty((B, context_len * D), dtype=np.float32)
        for j in range(context_len):
            inp[:, j*D:(j+1)*D] = tok_emb[X_batch[:, j]] + pos_emb[j]
        hidden = inp @ W1 + b1
        hidden_relu = np.maximum(hidden, 0)
        logits = hidden_relu @ W2 + b2
        return inp, hidden, hidden_relu, logits
    
    def softmax_cross_entropy_grad(logits, y_batch):
        B = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        grad_logits = probs
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        return grad_logits.astype(np.float32)
    
    n = N
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    print(f"Training {epochs} epochs on {n} samples", file=sys.stderr)
    
    for epoch in range(epochs):
        for s in range(0, n, BATCH):
            e = min(s + BATCH, n)
            X_batch = X[s:e]
            y_batch = y[s:e]
            B = e - s
            
            # Forward
            inp, hidden, hidden_relu, logits = forward_batch(X_batch)
            
            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)
            
            # Backprop
            grad_W2 = hidden_relu.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden_relu = grad_logits @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)
            grad_W1 = inp.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)
            grad_inp = grad_hidden @ W1.T
            
            # Embedding gradients
            grad_tok_emb = np.zeros_like(tok_emb)
            grad_pos_emb = np.zeros_like(pos_emb)
            for j in range(context_len):
                g = grad_inp[:, j*D:(j+1)*D]
                np.add.at(grad_tok_emb, X_batch[:, j], g)
                grad_pos_emb[j] = g.sum(axis=0)
            
            grads = [grad_tok_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            
            # L2 regularization
            grads[0] += L2 * tok_emb
            grads[1] += L2 * pos_emb
            grads[2] += L2 * W1
            grads[4] += L2 * W2
            
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch+1}/{epochs}", file=sys.stderr)
    
    # Export weights: magic, D, H, C, context_len; then all arrays float32 little-endian
    magic = 0x454D4231  # 'EMB1'
    header = struct.pack('<5i', magic, D, H, C, context_len)
    out_bytes = header
    out_bytes += tok_emb.astype('<f4').tobytes()
    out_bytes += pos_emb.astype('<f4').tobytes()
    out_bytes += W1.astype('<f4').tobytes()
    out_bytes += b1.astype('<f4').tobytes()
    out_bytes += W2.astype('<f4').tobytes()
    out_bytes += b2.astype('<f4').tobytes()
    
    open(sys.argv[4], "wb").write(out_bytes)
    print(f"Written {len(out_bytes)} bytes to {sys.argv[4]}", file=sys.stderr)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input: 16-byte records, output: 1-byte class index.
 * Weights: magic, D, H, C, context_len; tok_emb[C][D], pos_emb[context_len][D], W1[context_len*D][H], b1[H], W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3], context_len = hd[4];
    if (C < 1 || C > 256 || context_len != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    
    long expected = 20
        + (long)C * D * 4
        + (long)context_len * D * 4
        + (long)context_len * D * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    
    const float *p = (const float *)(hd + 5);
    const float *tok_emb = p; p += (long)C * D;
    const float *pos_emb = p; p += (long)context_len * D;
    const float *W1 = p; p += (long)context_len * D * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inp = malloc(sizeof(float) * context_len * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != context_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, context_len); return 3; }
        
        // Build input vector: concat(tok_emb[xi[j]] + pos_emb[j])
        for (int j = 0; j < context_len; j++) {
            const float *te = tok_emb + (long)xi[j] * D;
            const float *pe = pos_emb + (long)j * D;
            float *out = inp + (long)j * D;
            for (int d = 0; d < D; d++) out[d] = te[d] + pe[d];
        }
        
        // Hidden layer: hidden = ReLU(inp @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int id = 0; id < context_len * D; id++) {
                sum += inp[id] * W1[(long)id * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        
        // Output layer: logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }
        
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    
    return 0;
}
```