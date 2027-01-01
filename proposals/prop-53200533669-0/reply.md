```hypothesis
The anomaly task involves 64-sample quantized sinusoids where anomalies are local disruptions (spikes, level shifts, frequency changes). A trigram embedding model (label-ngramembed) captures local temporal patterns by embedding overlapping 3-byte windows, summing them, and classifying with a linear layer. This exploits the fact that anomalies alter local byte correlations more than per-byte statistics. The model adds only O(d) lookup-add operations over the linear baseline. If dev accuracy does not exceed 0.988, the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
NGRAM = 3
NUM_BUCKETS = 4096
D = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4E47524D  # 'NGRM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Precompute trigram indices for all windows
    # indices shape (n, d-NGRAM+1)
    num_trigrams = d - NGRAM + 1
    indices = np.zeros((n, num_trigrams), dtype=np.int32)
    for i in range(num_trigrams):
        # hash = (b0<<16)|(b1<<8)|b2
        h = (X[:, i].astype(np.int32) << 16) | (X[:, i+1].astype(np.int32) << 8) | X[:, i+2].astype(np.int32)
        indices[:, i] = h & (NUM_BUCKETS - 1)

    # Parameters
    E = (rng.uniform(-1, 1, (NUM_BUCKETS, D)) * math.sqrt(6.0 / D)).astype(np.float32)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [E, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            idx_trigrams = indices[idx]          # (B, T)
            yy = y[idx]                          # (B,)
            B = len(idx)

            # Forward
            emb = E[idx_trigrams]                # (B, T, D)
            sum_emb = emb.sum(axis=1)            # (B, D)
            logits = sum_emb @ W + b             # (B, C)
            # Softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss gradient
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            # Gradients
            dW = sum_emb.T @ dlogits + 2 * L2 * W
            db = dlogits.sum(axis=0) + 2 * L2 * b
            dsum_emb = dlogits @ W.T             # (B, D)

            # Backprop to embeddings
            dE = np.zeros_like(E)
            # Flatten
            flat_idx = idx_trigrams.ravel()
            flat_dsum = np.repeat(dsum_emb, num_trigrams, axis=0)
            np.add.at(dE, flat_idx, flat_dsum)
            dE += 2 * L2 * E

            grads = [dE, dW, db]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    # Header: magic, d, NGRAM, NUM_BUCKETS, D, C (6 int32)
    header = struct.pack("<6i", MAGIC, d, NGRAM, NUM_BUCKETS, D, C)
    body = E.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* Trigram embedding model for label tasks: ./infer weights.bin in.rec N */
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
    if (nw < 24 || hd[0] != 0x4E47524D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], NGRAM = hd[2], NUM_BUCKETS = hd[3], D = hd[4], C = hd[5];
    if (C < 1 || C > 256 || NGRAM != 3) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 24L + 4L * ((long)NUM_BUCKETS * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 6);
    const float *W = E + (long)NUM_BUCKETS * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < D; j++) acc[j] = 0.0f;

        for (int p = 0; p <= d - NGRAM; p++) {
            uint32_t h = (xi[p] << 16) | (xi[p+1] << 8) | xi[p+2];
            uint32_t idx = h & (NUM_BUCKETS - 1);
            const float *e = E + (long)idx * D;
            for (int j = 0; j < D; j++) acc[j] += e[j];
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < D; j++) sum += acc[j] * W[(long)j * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```