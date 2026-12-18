```hypothesis
Family: label-tdiff-linear (temporal-difference linear). Anomalies (spike, level shift, frequency change) create sharp signatures in first and second differences of the sinusoid samples. Adding diff1 and diff2 as features per timestep gives the linear model direct access to these signatures without needing a hidden layer. If dev accuracy does not exceed label-linear, the hypothesis fails.
```
```python
"""label-tdiff-linear: linear model on raw bytes + first/second differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x54444631, d, C, feat_mult(=3); float32 W[(d*3)][C], b[C].
Features per position j: x[j], x[j]-x[j-1], x[j]-2*x[j-1]+x[j-2] (zero-padded).
Training normalizes per feature (z-score), then weights are denormalized for inference."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54444631  # 'TDF1'
FEAT_MULT = 3  # raw, diff1, diff2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, d) uint8 -> (n, d*3) float32 features: raw, diff1, diff2."""
    n, d = X.shape
    Xf = X.astype(np.float32)
    feats = np.empty((n, d * FEAT_MULT), dtype=np.float32)
    # raw
    feats[:, 0::3] = Xf
    # diff1: x[j] - x[j-1], with x[-1]=0
    diff1 = np.empty_like(Xf)
    diff1[:, 0] = Xf[:, 0]
    diff1[:, 1:] = Xf[:, 1:] - Xf[:, :-1]
    feats[:, 1::3] = diff1
    # diff2: x[j] - 2*x[j-1] + x[j-2], zero-padded
    diff2 = np.empty_like(Xf)
    diff2[:, 0] = Xf[:, 0]
    diff2[:, 1] = Xf[:, 1] - Xf[:, 0]
    diff2[:, 2:] = Xf[:, 2:] - 2 * Xf[:, 1:-1] + Xf[:, :-2]
    feats[:, 2::3] = diff2
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    # Extract features
    Z = extract_features(X_bytes)  # (n, d*3)
    k = Z.shape[1]

    # Normalize per feature (z-score)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z_norm = (Z - mu) / sd

    # Train logistic regression with Adam (same as label-linear)
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits, dtype=np.float32)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Denormalize weights: W_denorm = W_norm / sd, b_denorm = b_norm - sum(W_norm * mu / sd)
    W_denorm = (W / sd).astype(np.float32)
    b_denorm = (b - (W * (mu / sd)).sum(axis=0)).astype(np.float32)

    # Write weights.bin
    # Header: magic, d, C, feat_mult (4 int32)
    # Then W_denorm [(d*3) * C] float32, then b_denorm [C] float32
    header = struct.pack("<4i", MAGIC, d, C, FEAT_MULT)
    out = header + W_denorm.astype("<f4").tobytes() + b_denorm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tdiff-linear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Features per position: raw, diff1, diff2.
 * Weight format: magic 0x54444631, d, C, feat_mult(=3); float32 W[(d*3)][C], b[C].
 * Output: one byte per record (class index 0..C-1). */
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
    if (nw < 16 || hd[0] != 0x54444631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], feat_mult = hd[3];
    if (C < 1 || C > 256 || feat_mult != 3) { fprintf(stderr, "bad weights header\n"); return 3; }
    int k = d * feat_mult;
    long expected = 16L + (long)k * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *feats = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Compute features on the fly: raw, diff1, diff2
        // feats layout: [raw0, diff1_0, diff2_0, raw1, diff1_1, diff2_1, ...]
        int fidx = 0;
        float prev1 = 0.0f, prev2 = 0.0f;
        for (int j = 0; j < d; j++) {
            float cur = (float)xi[j];
            feats[fidx++] = cur;                    // raw
            feats[fidx++] = cur - prev1;            // diff1
            feats[fidx++] = cur - 2.0f * prev1 + prev2; // diff2
            prev2 = prev1;
            prev1 = cur;
        }

        // Scores = feats @ W + b
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < k; f++) {
            float xf = feats[f];
            if (xf != 0.0f) {
                const float *wf = W + (long)f * C;
                for (int c = 0; c < C; c++) scores[c] += xf * wf[c];
            }
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```