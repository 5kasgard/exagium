```hypothesis
We propose a feedforward neural language model with shared character embeddings and one ReLU hidden layer. The model maps each of the 16 context bytes to a dense embedding (shared across positions), concatenates them, and passes through a hidden layer to predict the next character. This captures nonlinear interactions between context characters while having fewer parameters than per-position one-hot models, which should improve generalization on the small tinyshakespeare dataset. The architecture is known to outperform n-gram models like Kneser-Ney on character-level tasks when context is short. If dev accuracy does not exceed 0.5157, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
D = 64          # embedding dimension
H = 128         # hidden layer size
LR = 1e-3       # learning rate
BATCH = 64      # minibatch size
EPOCHS = 20     # training epochs
SEED = 1        # deterministic seed
L2 = 1e-5       # weight decay

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]
    d = card["input"]["bytes"]  # 16

    # Build byte->class index mapping
    byte_to_class = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Convert input bytes to class indices
    X = byte_to_class[X_bytes]  # shape (n, 16), values 0..64

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # Embedding: (65, D)
    Emb = (rng.normal(0, 0.01, (C, D))).astype(np.float32)
    # Input to hidden: (16*D, H)
    W1 = (rng.normal(0, math.sqrt(2.0 / (16 * D)), (16 * D, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # Hidden to output: (H, C)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [Emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(X_idx):
        # X_idx: (batch, 16) int32
        batch = X_idx.shape[0]
        # Embedding lookup: (batch, 16, D)
        emb = Emb[X_idx]
        # Flatten to (batch, 16*D)
        x = emb.reshape(batch, 16 * D)
        # Hidden layer
        h = x @ W1 + b1
        h = np.maximum(h, 0)  # ReLU
        # Output layer
        logits = h @ W2 + b2
        return logits, h, x

    def loss_and_grad(logits, y_batch, h, x):
        batch = logits.shape[0]
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient on logits
        grad_logits = probs
        grad_logits[np.arange(batch), y_batch] -= 1.0
        grad_logits /= batch
        # Gradients for W2, b2
        grad_W2 = h.T @ grad_logits
        grad_b2 = grad_logits.sum(axis=0)
        # Backprop to hidden
        grad_h = grad_logits @ W2.T
        grad_h[h <= 0] = 0  # ReLU derivative
        # Gradients for W1, b1
        grad_W1 = x.T @ grad_h
        grad_b1 = grad_h.sum(axis=0)
        # Backprop to embeddings
        grad_x = grad_h @ W1.T  # (batch, 16*D)
        grad_emb = np.zeros_like(Emb)
        # Reshape grad_x to (batch, 16, D)
        grad_x_3d = grad_x.reshape(batch, 16, D)
        # Accumulate gradients for each position
        for pos in range(16):
            idx = X_idx[:, pos]  # (batch,)
            np.add.at(grad_emb, idx, grad_x_3d[:, pos, :])
        # L2 regularization
        grad_W2 += L2 * W2
        grad_W1 += L2 * W1
        grad_emb += L2 * Emb
        return grad_emb, grad_W1, grad_b1, grad_W2, grad_b2

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, h, x = forward(X_batch)
            grads = loss_and_grad(logits, y_batch, h, x)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Format: magic, d, D, H, C (5 int32)
    # Then Emb (C*D float32), W1 (16*D*H float32), b1 (H float32), W2 (H*C float32), b2 (C float32)
    magic = 0x454D424C  # "L B M E" in little-endian
    out = struct.pack("<5i", magic, d, D, H, C)
    out += Emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20 + 4L * ( (long)C * D + (long)16 * D * H + H + (long)H * C + C );
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *Emb = (const float *)(hd + 5);
    const float *W1 = Emb + (long)C * D;
    const float *b1 = W1 + (long)16 * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    // Build byte->class mapping (same as training)
    const char *class_chars[] = {
        "\n", " ", "!", "$", "&", "'", ",", "-", ".", "3",
        ":", ";", "?", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"
    };
    int map[256];
    for (int i = 0; i < 256; i++) map[i] = -1;
    for (int i = 0; i < 65; i++) map[(unsigned char)class_chars[i][0]] = i;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * 16 * D);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int p = 0; p < 16; p++) {
            int cls = map[xi[p]];
            if (cls < 0) cls = 0; // fallback
            const float *e = Emb + (long)cls * D;
            float *dst = emb_concat + p * D;
            for (int j = 0; j < D; j++) dst[j] = e[j];
        }

        // Hidden layer: hidden = ReLU(emb_concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < 16 * D; j++) sum += emb_concat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: scores = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```