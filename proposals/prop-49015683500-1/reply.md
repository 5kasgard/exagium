```hypothesis
We propose label-embedmlp: a neural probabilistic language model with shared byte embeddings (65×32), one ReLU hidden layer (128 units), and a linear output. It should capture sequential dependencies better than fixed-order n-grams and beat label-kn (0.5157 dev accuracy) because it learns distributed representations and non-linear interactions across the 16-byte context. If dev accuracy is below 0.50, the hypothesis fails.
```

```python
import json, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding dimension
H = 128         # hidden size
BATCH = 64
LR = 1e-3
L2 = 1e-5
EPOCHS = 20
SEED = 1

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
    V = card["classes"]          # 65
    class_chars = card["class_chars"]
    context_len = card["input"]["bytes"]  # 16

    # Build byte->class index mapping (256 bytes, 255 = unknown)
    byte_to_idx = {ord(c): i for i, c in enumerate(class_chars)}
    mapping = np.full(256, 255, dtype=np.uint8)
    for b, idx in byte_to_idx.items():
        mapping[b] = idx

    X_bytes = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_bytes)

    # Convert input bytes to class indices
    X_idx = np.zeros((n, context_len), dtype=np.int32)
    for i, seq in enumerate(X_bytes):
        for j, b in enumerate(seq):
            idx = mapping[b]
            if idx == 255:
                idx = 0
            X_idx[i, j] = idx

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    embeddings = rng.normal(0, 1.0/np.sqrt(E), size=(V, E)).astype(np.float32)
    W1 = rng.uniform(-1, 1, (context_len*E, H)).astype(np.float32) * np.sqrt(6.0 / (context_len*E + H))
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.uniform(-1, 1, (H, V)).astype(np.float32) * np.sqrt(6.0 / (H + V))
    b2 = np.zeros(V, dtype=np.float32)

    params = [embeddings, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_idx[idx]
            yy = y[idx]
            bsz = len(yy)

            # Forward
            emb = embeddings[x]                 # (bsz, 16, E)
            concat = emb.reshape(bsz, -1)       # (bsz, 16*E)
            hidden_pre = concat @ W1 + b1
            hidden = np.maximum(hidden_pre, 0)
            logits = hidden @ W2 + b2

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(bsz), yy] -= 1.0
            dlogits /= bsz

            # Backward
            dW2 = hidden.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)

            dh = dlogits @ W2.T
            dh[hidden_pre <= 0] = 0.0

            dW1 = concat.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)

            dconcat = dh @ W1.T                 # (bsz, 16*E)
            demb = dconcat.reshape(bsz, context_len, E)

            # Embedding gradients (scatter-add)
            dembeddings = np.zeros_like(embeddings)
            np.add.at(dembeddings, x.reshape(-1), demb.reshape(-1, E))

            grads = [dembeddings, dW1, db1, dW2, db2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<I", 0x454D4244))          # magic "EMBD"
        f.write(struct.pack("<IIIII", V, E, H, context_len, 256))
        f.write(mapping.tobytes())
        f.write(embeddings.astype("<f4").tobytes())
        f.write(W1.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())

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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }

    uint32_t V = *(uint32_t*)(wb+4);
    uint32_t E = *(uint32_t*)(wb+8);
    uint32_t H = *(uint32_t*)(wb+12);
    uint32_t context_len = *(uint32_t*)(wb+16);
    uint32_t mapping_size = *(uint32_t*)(wb+20);
    if (V != 65 || context_len != 16 || mapping_size != 256) {
        fprintf(stderr, "unexpected header values\n"); return 3;
    }

    const unsigned char *mapping = wb + 24;
    const float *embeddings = (const float*)(wb + 24 + 256);
    const float *W1 = (const float*)(embeddings + V * E);
    const float *b1 = (const float*)(W1 + context_len * E * H);
    const float *W2 = (const float*)(b1 + H);
    const float *b2 = (const float*)(W2 + H * V);

    long expected = 24 + 256 + (V*E + context_len*E*H + H + H*V + V) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * context_len * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * V);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != context_len) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, context_len); return 3; }

        // Embedding lookup + concatenation
        for (int j = 0; j < context_len; j++) {
            uint8_t idx = mapping[xi[j]];
            if (idx == 255) idx = 0;
            const float *e = embeddings + idx * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < context_len * E; k++) sum += concat[k] * W1[k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < V; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * V + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < V; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```