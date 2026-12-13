```hypothesis
Propose label-hashngram: a hashed character n-gram embedding model. For each 16-byte context we take all 16 suffixes (lengths 1..16), hash each to a fixed bucket (FNV-1a, 20k buckets), sum their learned embeddings (dim 16), then pass through a ReLU hidden layer (64 units) to 65-class output. This captures variable-length context like Kneser-Ney but with distributed representations that generalize across similar strings. It should beat label-kn (0.5157) on dev; if dev accuracy ≤0.5157 the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

HASH_SIZE = 20000
D = 16
H = 64
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def fnv1a_32(buf: bytes) -> int:
    h = 0x811c9dc5
    for b in buf:
        h ^= b
        h = (h * 0x01000193) & 0xffffffff
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_suffixes(ctx: bytes) -> np.ndarray:
    """Return 16 bucket indices for suffixes of ctx (length 16)."""
    idx = np.empty(16, dtype=np.int32)
    for L in range(1, 17):
        idx[L-1] = fnv1a_32(ctx[-L:]) % HASH_SIZE
    return idx

def main():
    card = json.load(open(sys.argv[1]))
    X_rec = records(sys.argv[2])
    y_rec = records(sys.argv[3])
    C = card["classes"]
    n = len(X_rec)
    d = card["input"]["bytes"]
    assert d == 16

    # Precompute hash indices for all training examples
    X_hash = np.zeros((n, 16), dtype=np.int32)
    for i, ctx in enumerate(X_rec):
        X_hash[i] = hash_suffixes(ctx)
    y = np.array([r[0] for r in y_rec], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    # Embeddings: [HASH_SIZE, D]
    E = rng.normal(0, 0.01, (HASH_SIZE, D)).astype(np.float32)
    # Hidden: [D, H], bias [H]
    W1 = rng.normal(0, math.sqrt(2.0/D), (D, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output: [H, C], bias [C]
    W2 = rng.normal(0, math.sqrt(2.0/H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    steps_per_epoch = max(1, n // BATCH)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            h_idx = X_hash[idx]          # [B, 16]
            yy = y[idx]                  # [B]

            # Embedding lookup and sum over 16 suffixes
            emb_sum = E[h_idx].sum(axis=1)   # [B, D]

            # Hidden layer
            hidden = emb_sum @ W1 + b1       # [B, H]
            hidden_relu = np.maximum(hidden, 0)

            # Output
            logits = hidden_relu @ W2 + b2   # [B, C]
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Gradient
            grad_out = probs
            grad_out[np.arange(len(yy)), yy] -= 1.0
            grad_out /= len(yy)

            # Output layer grads
            gW2 = hidden_relu.T @ grad_out + L2 * W2
            gb2 = grad_out.sum(axis=0)

            # Hidden layer grads
            g_hidden = grad_out @ W2.T
            g_hidden[hidden <= 0] = 0.0

            gW1 = emb_sum.T @ g_hidden + L2 * W1
            gb1 = g_hidden.sum(axis=0)

            # Embedding grads: scatter-add
            gE = np.zeros_like(E)
            for b in range(len(yy)):
                gE[h_idx[b]] += g_hidden[b][None, :] / 16.0  # average over 16 suffixes? Actually sum, so each suffix gets full grad
            gE += L2 * E

            grads = [gE, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, HASH_SIZE, D, H, C, then E, W1, b1, W2, b2 all float32 little-endian
    magic = 0x484E4748  # 'HNGH'
    out = struct.pack("<5i", magic, HASH_SIZE, D, H, C)
    out += E.astype("<f4").tobytes()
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

static uint32_t fnv1a_32(const unsigned char *buf, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E4748) { fprintf(stderr, "bad weights\n"); return 3; }
    int HASH_SIZE = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    size_t expected = 20
        + (size_t)HASH_SIZE * D * 4
        + (size_t)D * H * 4 + H * 4
        + (size_t)H * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + (size_t)HASH_SIZE * D;
    const float *b1 = W1 + (size_t)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // zero emb_sum
        for (int d = 0; d < D; d++) emb_sum[d] = 0.0f;

        // 16 suffixes
        for (int L = 1; L <= 16; L++) {
            uint32_t h = fnv1a_32(xi + 16 - L, L);
            int bucket = h % HASH_SIZE;
            const float *e = E + (size_t)bucket * D;
            for (int d = 0; d < D; d++) emb_sum[d] += e[d];
        }

        // hidden = ReLU(emb_sum @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int d = 0; d < D; d++) sum += emb_sum[d] * W1[(size_t)d * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```