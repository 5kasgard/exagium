```hypothesis
Family: label-fourier-linear. A fixed 8-bin DFT (DC + 7 harmonics) extracts 16 frequency-domain features from the 64-sample windows, followed by a linear classifier. Anomalies (spikes, level shifts, frequency changes) manifest strongly in low-frequency magnitudes/phases, so this representation should separate classes better than raw-sample linear models while adding only ~1K multiply-adds per item. If dev accuracy does not exceed label-linear, the DFT features are insufficient for this task.
```

```python
"""label-fourier-linear: fixed 8-bin DFT features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

K = 8                 # number of DFT bins (0..K-1)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464C4631    # 'FLF1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # dequantize: (x+4)/8*255 -> x_float = (x/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # precompute DFT basis (cos, sin) for k=0..K-1, n=0..d-1
    n_arr = np.arange(d, dtype=np.float32)
    cos_table = np.zeros((K, d), dtype=np.float32)
    sin_table = np.zeros((K, d), dtype=np.float32)
    for k in range(K):
        angle = 2.0 * np.pi * k * n_arr / d
        cos_table[k] = np.cos(angle)
        sin_table[k] = np.sin(angle)

    # compute features: for each sample, 2*K features (real, imag per bin)
    # bin 0 (DC) has imag=0, but we keep both for simplicity
    feats = np.zeros((n, 2 * K), dtype=np.float32)
    for i in range(n):
        x = X[i]
        for k in range(K):
            feats[i, 2*k]   = np.dot(x, cos_table[k])
            feats[i, 2*k+1] = np.dot(x, sin_table[k])

    # linear model (logistic regression) with Adam
    rng = np.random.default_rng(SEED)
    W = np.zeros((2*K, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    params = [W, b]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = feats[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # write weights file
    # header: magic, K, C, d (uint32 each)
    # cos_table: K*d floats
    # sin_table: K*d floats
    # W: (2*K)*C floats (row-major: feature major, then class)
    # b: C floats
    out = struct.pack("<4I", MAGIC, K, C, d)
    out += cos_table.astype("<f4").tobytes()
    out += sin_table.astype("<f4").tobytes()
    # W is (2*K, C); we need class-major for inference? Infer expects weights[C][2*K].
    # So we transpose to (C, 2*K) and write row by row.
    W_out = W.T.astype("<f4")  # shape (C, 2*K)
    out += W_out.tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fourier-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized samples). Output record: 1 byte (class 0/1).
 * Weights file format (little-endian):
 *   uint32 magic (0x464C4631), K, C, d
 *   float cos_table[K][d], sin_table[K][d]
 *   float weights[C][2*K], biases[C] */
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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464C4631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], C = hd[2], d = hd[3];
    if (C != 2 || d != 64 || K != 8) { fprintf(stderr, "unexpected header values\n"); return 3; }

    // pointer arithmetic: after 4 uint32s
    const float *cos_table = (const float *)(hd + 4);
    const float *sin_table = cos_table + (size_t)K * d;
    const float *weights   = sin_table + (size_t)K * d;  // size C * (2*K)
    const float *biases    = weights   + (size_t)C * (2*K);

    // expected file size
    size_t expected = 16 + (size_t)K * d * 2 * 4 + (size_t)C * (2*K) * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * 2 * K);
    float *scores   = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // dequantize: x_float = (x/255)*8 - 4
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // compute DFT features for bins 0..K-1
        for (int bin = 0; bin < K; bin++) {
            float real = 0.0f, imag = 0.0f;
            const float *cos_row = cos_table + (size_t)bin * d;
            const float *sin_row = sin_table + (size_t)bin * d;
            for (int j = 0; j < d; j++) {
                real += xf[j] * cos_row[j];
                imag += xf[j] * sin_row[j];
            }
            features[2*bin]   = real;
            features[2*bin+1] = imag;
        }

        // linear classification
        for (int c = 0; c < C; c++) {
            float sum = biases[c];
            const float *w = weights + (size_t)c * (2*K);
            for (int f = 0; f < 2*K; f++) sum += features[f] * w[f];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```