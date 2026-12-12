```hypothesis
Family: label-ngram-mlp. Combines explicit high-order n-gram statistics (orders 1–3) with a small MLP that learns to interpolate and correct them. The MLP sees the full conditional distributions from each order, allowing context-dependent weighting that fixed interpolation cannot capture. This should beat Kneser-Ney on this character-level task because the MLP can model complex interactions between n-gram orders. If dev accuracy does not exceed 0.5157, the approach fails.
```

```python
"""label-ngram-mlp: n-gram probabilities (orders 1-3) + 1-hidden-layer MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4E474D4C, version, order1_ctx, order2_ctx, order3_ctx, num_classes, hidden_size;
float32 prob1[order1_ctx*C], prob2[order2_ctx*C], prob3[order3_ctx*C],
W1[195*H], b1[H], W2[H*C], b2[C] (all little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
H = 128
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 20
SMOOTH = 0.1
C = 65
VOCAB = 65
POW65 = [1, VOCAB, VOCAB*VOCAB, VOCAB*VOCAB*VOCAB]  # 65^0,1,2,3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def flatten_ctx(ctx, order):
    idx = 0
    for b in ctx:
        idx = idx * VOCAB + b
    return idx

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16 and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    N = X.shape[0]

    # Count n-grams from each 17-byte sequence (context + target)
    count1 = np.zeros((VOCAB, VOCAB), dtype=np.uint32)
    count2 = np.zeros((POW65[2], VOCAB), dtype=np.uint32)
    count3 = np.zeros((POW65[3], VOCAB), dtype=np.uint32)

    for i in range(N):
        seq = np.concatenate([X[i], y[i:i+1]])  # 17 bytes
        for pos in range(1, 17):
            # order 1
            c1 = seq[pos-1]
            count1[c1, seq[pos]] += 1
            if pos >= 2:
                c2 = flatten_ctx(seq[pos-2:pos], 2)
                count2[c2, seq[pos]] += 1
            if pos >= 3:
                c3 = flatten_ctx(seq[pos-3:pos], 3)
                count3[c3, seq[pos]] += 1

    # Smoothed probabilities
    def smooth_probs(cnt):
        tot = cnt.sum(axis=1, keepdims=True) + VOCAB * SMOOTH
        return ((cnt + SMOOTH) / tot).astype(np.float32)

    prob1 = smooth_probs(count1)
    prob2 = smooth_probs(count2)
    prob3 = smooth_probs(count3)

    # Build features: for each example, concat prob1[last1], prob2[last2], prob3[last3]
    Z = np.zeros((N, 195), dtype=np.float32)
    for i in range(N):
        last1 = X[i, 15]
        last2 = flatten_ctx(X[i, 14:16], 2)
        last3 = flatten_ctx(X[i, 13:16], 3)
        Z[i, 0:65] = prob1[last1]
        Z[i, 65:130] = prob2[last2]
        Z[i, 130:195] = prob3[last3]

    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (195, H)) * math.sqrt(6.0 / 195)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, targets):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(targets)), targets] -= 1.0
        return (probs / len(targets)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = g @ W2.T
            gh[h <= 0] = 0.0
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h_relu.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x4E474D4C  # 'NGML'
    version = 1
    header = struct.pack("<7I", magic, version, VOCAB, POW65[2], POW65[3], C, H)
    out = bytearray()
    out += header
    out += prob1.tobytes()
    out += prob2.tobytes()
    out += prob3.tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-ngram-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x4E474D4C || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t order1_ctx = hd[2], order2_ctx = hd[3], order3_ctx = hd[4], C = hd[5], H = hd[6];
    if (C != 65 || order1_ctx != 65 || order2_ctx != 4225 || order3_ctx != 274625) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t expected = 28
        + (size_t)order1_ctx * C * 4
        + (size_t)order2_ctx * C * 4
        + (size_t)order3_ctx * C * 4
        + 195 * H * 4
        + H * 4
        + H * C * 4
        + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *prob1 = (const float *)(hd + 7);
    const float *prob2 = prob1 + (size_t)order1_ctx * C;
    const float *prob3 = prob2 + (size_t)order2_ctx * C;
    const float *W1 = prob3 + (size_t)order3_ctx * C;
    const float *b1 = W1 + 195 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *output = malloc(sizeof(float) * C);
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // fetch n-gram probs for last 1,2,3 bytes
        int idx1 = xi[15];
        int idx2 = xi[14] * 65 + xi[15];
        int idx3 = (xi[13] * 65 + xi[14]) * 65 + xi[15];
        const float *p1 = prob1 + idx1 * C;
        const float *p2 = prob2 + idx2 * C;
        const float *p3 = prob3 + idx3 * C;

        // concatenate into temporary input (195 floats) and compute hidden layer
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < 65; j++) {
            float v = p1[j];
            const float *w = W1 + j * H;
            for (int h = 0; h < H; h++) hidden[h] += v * w[h];
        }
        for (int j = 0; j < 65; j++) {
            float v = p2[j];
            const float *w = W1 + (65 + j) * H;
            for (int h = 0; h < H; h++) hidden[h] += v * w[h];
        }
        for (int j = 0; j < 65; j++) {
            float v = p3[j];
            const float *w = W1 + (130 + j) * H;
            for (int h = 0; h < H; h++) hidden[h] += v * w[h];
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // output layer
        for (int c = 0; c < C; c++) output[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float v = hidden[h];
            const float *w = W2 + h * C;
            for (int c = 0; c < C; c++) output[c] += v * w[c];
        }

        // argmax
        best = 0;
        for (int c = 1; c < C; c++) if (output[c] > output[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```