```hypothesis
Family: label-embsum (position-specific byte embeddings summed, then a one-hidden-layer MLP).
Why: Character-level language modeling benefits from distributed representations of context bytes; summing position-specific embeddings captures n-gram-like interactions without the sparsity of one-hot linear models, and the hidden layer adds non-linear combination. This is essentially a shallow neural language model (Bengio et al. 2003) adapted to fixed 16-byte context.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-linear by >5×, the hypothesis fails.
```

```python
"""label-embsum: position-specific byte embeddings summed -> ReLU hidden -> softmax.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x454D4253 ('EMBS'), d=16, D, H, C=65
  float32 emb[d][256][D]   (position, byte, embedding)
  float32 W1[D][H], b1[H]
  float32 W2[H][C], b2[C]
"""
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
D = 16          # embedding dimension
H = 64          # hidden units
SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 256
EPOCHS = 10
CLIP = 1.0      # gradient clipping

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 0.01, (d, 256, D)).astype(np.float32))   # [d, 256, D]
    W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, H)).astype(np.float32))
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32))
    b2 = np.zeros(C, np.float32)

    # Adam state
    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(Xb):
        # Xb: [B, d] uint8
        B = Xb.shape[0]
        # sum embeddings
        e = emb[np.arange(d), Xb.T].transpose(1, 0, 2)   # [B, d, D]
        h = e.sum(axis=1)                                # [B, D]
        h = h @ W1 + b1
        h = np.maximum(h, 0, dtype=np.float32)           # ReLU
        logits = h @ W2 + b2
        return logits, h, e

    def backward(logits, yb, h, e):
        B = logits.shape[0]
        # softmax + cross-entropy gradient
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        # grad W2, b2
        gW2 = h.T @ probs + L2 * W2
        gb2 = probs.sum(axis=0)
        # grad hidden
        gh = probs @ W2.T
        gh[h == 0] = 0.0  # ReLU derivative
        # grad W1, b1
        gW1 = e.sum(axis=1).T @ gh + L2 * W1
        gb1 = gh.sum(axis=0)
        # grad embeddings
        gemb = np.zeros_like(emb)
        # e shape [B, d, D], gh shape [B, H] -> we need to scatter gh @ W1.T to positions
        # Actually grad of sum_e = gh @ W1.T  [B, D]
        gsum = gh @ W1.T                                # [B, D]
        # each position gets the same gsum (since sum)
        for j in range(d):
            np.add.at(gemb[j], Xb[:, j], gsum)
        gemb += L2 * emb
        return [gemb, gW1, gb1, gW2, gb2]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h, e = forward(Xb)
            grads = backward(logits, yb, h, e)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                # clip
                np.clip(gr, -CLIP, CLIP, out=gr)
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    out = struct.pack("<5i", 0x454D4253, d, D, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embsum inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D4253, d=16, D, H, C=65
 *   float emb[d][256][D]
 *   float W1[D][H], b1[H]
 *   float W2[H][C], b2[C]
 */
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
    if (nw < 20 || hd[0] != 0x454D4253) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    long expected = 20L
        + 4L * d * 256 * D
        + 4L * D * H + 4L * H
        + 4L * H * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);
    float *sum_emb = (float *)malloc(sizeof(float) * D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // sum embeddings
        memset(sum_emb, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int dd = 0; dd < D; dd++) sum_emb[dd] += e[dd];
        }

        // hidden = ReLU(sum_emb @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int dd = 0; dd < D; dd++) acc += sum_emb[dd] * W1[(long)dd * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```