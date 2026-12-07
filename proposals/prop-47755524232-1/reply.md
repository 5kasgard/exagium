```hypothesis
Family: label-pos-mlp. Position-specific embeddings capture the distinct role of each context byte (e.g., first vs last) better than shared embeddings or linear models. A single ReLU hidden layer adds nonlinear mixing. This should surpass n-gram models on fixed-context character prediction. Failure to beat 0.5157 would indicate that position-specific embeddings are insufficient for long-range dependencies.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
EMBED_DIM = 32
HIDDEN_SIZE = 128
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 10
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
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    class_chars = card["class_chars"]
    # Build byte to vocab mapping
    byte_to_vocab = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_vocab[ord(ch)] = idx

    # Load data
    X_bytes = records(sys.argv[2])  # list of 16-byte strings
    y_bytes = records(sys.argv[3])  # list of 1-byte strings (class index)
    N = len(X_bytes)
    # Convert to indices
    X = np.zeros((N, d), dtype=np.int32)
    for i, rec in enumerate(X_bytes):
        for j, b in enumerate(rec):
            v = byte_to_vocab[b]
            if v == 255:
                v = 0  # fallback
            X[i, j] = v
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    pos_emb = rng.normal(0, 0.1, size=(d, C, EMBED_DIM)).astype(np.float32)
    fan_in = d * EMBED_DIM
    W1 = rng.normal(0, math.sqrt(2.0 / fan_in), size=(fan_in, HIDDEN_SIZE)).astype(np.float32)
    b1 = np.zeros(HIDDEN_SIZE, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / HIDDEN_SIZE), size=(HIDDEN_SIZE, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [pos_emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    indices = np.arange(N)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, N, BATCH):
            idx = indices[start:start+BATCH]
            x_idx = X[idx]  # (B, d)
            y_batch = y[idx]
            B = len(idx)

            # Gather embeddings
            x_emb = pos_emb[np.arange(d)[None, :], x_idx]  # (B, d, E)
            x_flat = x_emb.reshape(B, -1)  # (B, d*E)

            # Forward
            h_pre = x_flat @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            # Backward
            dW2 = h.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ W2.T
            dh[h_pre <= 0] = 0.0
            dW1 = x_flat.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)
            dx_flat = dh @ W1.T  # (B, d*E)
            dx_emb = dx_flat.reshape(B, d, EMBED_DIM)

            # Gradient for pos_emb
            dpos_emb = np.zeros_like(pos_emb)
            for p in range(d):
                idx_p = x_idx[:, p]
                np.add.at(dpos_emb[p], idx_p, dx_emb[:, p, :])

            grads = [dpos_emb, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x504F5331  # 'POS1'
    header = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN_SIZE, C)
    mapping_bytes = byte_to_vocab.tobytes()
    param_bytes = b""
    for p in params:
        param_bytes += p.astype("<f4").tobytes()
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(mapping_bytes)
        f.write(param_bytes)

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
    uint32_t k = buf[*pos] | (buf[*pos+1] << 8) | (buf[*pos+2] << 16) | ((uint32_t)buf[*pos+3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | (wb[1] << 8) | (wb[2] << 16) | ((uint32_t)wb[3] << 24);
    if (magic != 0x504F5331) { fprintf(stderr, "bad weights magic\n"); return 3; }
    if (nw < 4 + 4*4 + 256) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t *hd = (int32_t *)(wb + 4);
    int d = hd[0];
    int embed_dim = hd[1];
    int hidden_size = hd[2];
    int vocab_size = hd[3];
    uint8_t *byte_to_vocab = wb + 4 + 4*4;
    float *pos_emb = (float *)(byte_to_vocab + 256);
    float *W1 = pos_emb + (size_t)d * vocab_size * embed_dim;
    float *b1 = W1 + (size_t)d * embed_dim * hidden_size;
    float *W2 = b1 + hidden_size;
    float *b2 = W2 + (size_t)hidden_size * vocab_size;

    size_t expected = 4 + 4*4 + 256
        + (size_t)d * vocab_size * embed_dim * sizeof(float)
        + (size_t)d * embed_dim * hidden_size * sizeof(float)
        + hidden_size * sizeof(float)
        + (size_t)hidden_size * vocab_size * sizeof(float)
        + vocab_size * sizeof(float);
    if (nw != (long)expected) {
        fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected);
        return 3;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_flat = malloc((size_t)d * embed_dim * sizeof(float));
    float *h = malloc((size_t)hidden_size * sizeof(float));
    float *logits = malloc((size_t)vocab_size * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int p = 0; p < d; p++) {
            uint8_t vocab_idx = byte_to_vocab[xi[p]];
            if (vocab_idx >= vocab_size) vocab_idx = 0;
            const float *emb = pos_emb + ((size_t)p * vocab_size + vocab_idx) * embed_dim;
            float *dest = x_flat + p * embed_dim;
            memcpy(dest, emb, embed_dim * sizeof(float));
        }

        for (int j = 0; j < hidden_size; j++) {
            float sum = b1[j];
            for (int k = 0; k < d * embed_dim; k++) {
                sum += x_flat[k] * W1[(size_t)k * hidden_size + j];
            }
            h[j] = sum > 0 ? sum : 0;
        }

        for (int c = 0; c < vocab_size; c++) {
            float sum = b2[c];
            for (int j = 0; j < hidden_size; j++) {
                sum += h[j] * W2[(size_t)j * vocab_size + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < vocab_size; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```