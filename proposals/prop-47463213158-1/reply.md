```hypothesis
Family: label-sembed (shared-embedding MLP). Uses a learned 32-d embedding for each of the 65 characters, shared across all 16 context positions, followed by one ReLU layer (128 units) and a linear output layer. Sharing embeddings captures character similarities and reduces parameters vs per-position one-hot models. Precomputing first-layer contributions per position/character yields fast inference. Expect to beat Kneser-Ney (0.5157) by learning distributed representations and nonlinear interactions. If dev accuracy < 0.50, the hypothesis fails.
```

```python
"""label-sembed: shared-embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 65-class character embedding (32-d) shared across 16 positions -> concatenated (512) -> ReLU(128) -> Linear(65).
Precomputes first-layer contributions T[16][65][128] for fast inference.
Exports: magic(0x53454D42), d=16, D=32, H=128, C=65, map[256](uint8), T[16*65*128](f32), b1[128](f32), W2[128*65](f32), b2[65](f32)."""
import json, math, struct, sys

import numpy as np

D, H = 32, 128
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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

    # mapping from byte value (0..255) to class index (0..64), 255 for unknown
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # convert input bytes to class indices (0..64)
    X = byte_to_class[X_bytes]          # (n, d) uint8
    # safety: any 255? (should not happen in training data)
    if np.any(X == 255):
        X[X == 255] = 0                 # map unknown to newline (class 0)

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    E = (rng.normal(0, 0.1, (C, D)) * math.sqrt(2.0 / C)).astype(np.float32)  # (C, D)
    W1 = (rng.normal(0, 0.1, (d * D, H)) * math.sqrt(2.0 / (d * D))).astype(np.float32)  # (d*D, H)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, 0.1, (H, C)) * math.sqrt(2.0 / H)).astype(np.float32)  # (H, C)
    b2 = np.zeros(C, np.float32)
    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # precompute block views of W1 for each position
    W1_blocks = [W1[j * D:(j + 1) * D] for j in range(d)]  # list of (D, H)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_idx = X[idx]          # (B, d) uint8
            yy = y[idx]             # (B,) int64

            # embed: (B, d, D)
            emb = E[x_idx]          # (B, d, D)
            # first layer: sum over positions of emb[j] @ W1_blocks[j] + b1
            hidden = np.zeros((len(yy), H), np.float32)
            for j in range(d):
                hidden += emb[:, j] @ W1_blocks[j]
            hidden += b1
            hidden_relu = np.maximum(hidden, 0)

            # output layer
            logits = hidden_relu @ W2 + b2  # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # gradients
            grad_W2 = hidden_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden_relu = grad_logits @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)

            grad_b1 = grad_hidden.sum(axis=0)
            grad_W1 = np.zeros_like(W1)
            grad_E = np.zeros_like(E)

            for j in range(d):
                block_grad = emb[:, j].T @ grad_hidden
                grad_W1[j * D:(j + 1) * D] = block_grad + L2 * W1_blocks[j]
                # accumulate embedding gradients
                np.add.at(grad_E, x_idx[:, j], grad_hidden @ W1_blocks[j].T)

            grads = [grad_E, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # precompute inference tables T[j][c] = E[c] @ W1_blocks[j]  (16, 65, H)
    T = np.zeros((d, C, H), np.float32)
    for j in range(d):
        T[j] = E @ W1_blocks[j]

    # write weights.bin
    magic = 0x53454D42  # 'BMES' little-endian
    header = struct.pack("<5i", magic, d, D, H, C)
    mapping = byte_to_class.astype(np.uint8).tobytes()
    out = header + mapping
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sembed inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0..64).
 * Weights format: magic(0x53454D42), d, D, H, C, map[256](uint8),
 *   T[d*65*H](f32), b1[H](f32), W2[H*C](f32), b2[C](f32). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x53454D42) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 256 + (long)d * 65 * H * 4 + H * 4 + (long)H * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const unsigned char *map = (const unsigned char *)(hd + 5);
    const float *T = (const float *)(map + 256);
    const float *b1 = T + (long)d * 65 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            unsigned char cls = map[xi[j]];
            if (cls >= 65) cls = 0;               // unknown -> newline
            const float *t = T + ((long)j * 65 + cls) * H;
            for (int h = 0; h < H; h++) hidden[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```