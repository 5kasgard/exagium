```hypothesis
We propose a feedforward network with shared character embeddings (label-embedmlp). By learning distributed representations of the 65 characters, the model captures similarities that n-grams miss, while the positional concatenation preserves order. With embedding size 16 and hidden size 128 (~42k parameters), it fits in cache for fast inference. We expect it to beat Kneser-Ney (0.5157) because embeddings generalize across contexts. If dev accuracy ≤ 0.5157, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split)
E = 16          # embedding size
H = 128         # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-char strings
    # Build byte -> class index mapping (0..64)
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # already class indices
    n = X_bytes.shape[0]

    # Map input bytes to class indices (should already be in 0..64)
    X = byte_to_class[X_bytes]
    # Sanity: all mapped
    assert np.all(X < 65)

    V = 65  # vocabulary size
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-0.1, 0.1, (V, E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_idx):
        # X_idx: (batch, d) int
        batch = X_idx.shape[0]
        # Embedding lookup
        emb_seq = emb[X_idx]                 # (batch, d, E)
        flat = emb_seq.reshape(batch, d * E) # (batch, d*E)
        h = flat @ W1 + b1
        h = np.maximum(h, 0)                 # ReLU
        logits = h @ W2 + b2
        return logits, h, flat

    def loss_and_grad(X_idx, y_idx):
        batch = X_idx.shape[0]
        logits, h, flat = forward(X_idx)
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(batch), y_idx] + 1e-12).mean()
        # Gradients
        dlogits = probs
        dlogits[np.arange(batch), y_idx] -= 1.0
        dlogits /= batch
        # Output layer
        dW2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ W2.T
        # ReLU
        dh[h == 0] = 0.0
        # Hidden layer
        dW1 = flat.T @ dh
        db1 = dh.sum(axis=0)
        dflat = dh @ W1.T
        # Embedding gradients
        demb = np.zeros_like(emb)
        demb_seq = dflat.reshape(batch, d, E)
        np.add.at(demb, X_idx, demb_seq)
        # L2 regularization
        dW1 += L2 * W1
        dW2 += L2 * W2
        return loss, [demb, dW1, db1, dW2, db2]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss
            batches += 1
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Optional: print progress
        # print(f"epoch {epoch+1}: loss {epoch_loss/batches:.4f}", file=sys.stderr)

    # Write weights.bin
    # Magic: 0x454D4244 ("EMBD" little-endian)
    # Header: magic, d, V, E, H, C (6 int32)
    header = struct.pack("<6i", 0x454D4244, d, V, E, H, C)
    # Mapping table: 256 uint8
    mapping = byte_to_class.tobytes()
    # Parameters in order: emb, W1, b1, W2, b2 (all float32 little-endian)
    param_bytes = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + mapping + param_bytes)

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
    if (nw < 24 + 256) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], V = hd[2], E = hd[3], H = hd[4], C = hd[5];
    if (d != 16 || V != 65 || C != 65 || E != 16 || H != 128) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t expected = 24 + 256 + (size_t)V*E + (size_t)d*E*H + H + (size_t)H*C + C;
    expected *= sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const unsigned char *map = wb + 24;
    const float *emb = (const float *)(wb + 24 + 256);
    const float *W1 = emb + (size_t)V * E;
    const float *b1 = W1 + (size_t)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *flat = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            unsigned char idx = map[xi[j]];
            if (idx >= V) { fprintf(stderr, "unknown byte %d at pos %d\n", xi[j], j); return 3; }
            const float *e = emb + (size_t)idx * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(flat * W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += flat[v] * W1[(size_t)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(size_t)u * C + c];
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