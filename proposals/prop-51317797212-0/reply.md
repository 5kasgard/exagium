```hypothesis
Family: label-cnn1d (tiny 1D CNN with per-position normalization, 16 filters of kernel 3, ReLU, global max pooling, linear classifier).  
Why: Anomalies (spikes, level shifts, frequency changes) are local or global spectral perturbations; a small convolutional layer can detect these patterns better than a linear model while adding only ~2k FLOPs/item.  
Failure: If dev accuracy does not exceed label-linear by at least 0.5% (absolute) or if CPU cost per item more than doubles.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score -> Conv1D(16 filters, kernel=3, padding=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Exported weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W[F][K], b[F], W2[F][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
F, K = 16, 3  # filters, kernel size


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization (ordinal)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float32) - mean) / std  # (n, d)

    rng = np.random.default_rng(SEED)
    # Conv weights: (F, K)
    W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / (K))).astype(np.float32)
    b = np.zeros(F, np.float32)
    # Linear weights: (F, C)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            # Conv: (B, d, F)
            conv = np.zeros((B, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    pos = k - 1  # -1,0,1
                    if pos == -1:
                        conv[:, 1:, f] += x[:, :-1, None] * W[f, k]
                    elif pos == 0:
                        conv[:, :, f] += x * W[f, k]
                    else:  # pos == 1
                        conv[:, :-1, f] += x[:, 1:, None] * W[f, k]
            conv += b
            h = np.maximum(conv, 0)  # ReLU
            # Global max pool over time
            pool = h.max(axis=1)     # (B, F)
            logits = pool @ W2 + b2  # (B, C)

            # Softmax cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B  # (B, C)

            # Backward
            dW2 = pool.T @ probs + L2 * W2
            db2 = probs.sum(axis=0)
            dpool = probs @ W2.T  # (B, F)

            # Max pool gradient: route to max positions
            dh = np.zeros_like(h)
            for f in range(F):
                max_pos = h[:, :, f].argmax(axis=1)
                for i in range(B):
                    dh[i, max_pos[i], f] = dpool[i, f]

            # ReLU gradient
            dconv = dh * (h > 0)

            # Conv gradient
            dW = np.zeros_like(W)
            db = np.zeros_like(b)
            for f in range(F):
                for k in range(K):
                    pos = k - 1
                    if pos == -1:
                        dW[f, k] = (x[:, :-1, None] * dconv[:, 1:, f:f+1]).sum() / B
                    elif pos == 0:
                        dW[f, k] = (x * dconv[:, :, f:f+1]).sum() / B
                    else:
                        dW[f, k] = (x[:, 1:, None] * dconv[:, :-1, f:f+1]).sum() / B
                db[f] = dconv[:, :, f].sum() / B
            dW += L2 * W

            grads = [dW, db, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mean.tobytes() + std.tobytes() +
            W.astype("<f4").tobytes() + b.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (d=64). Output: one byte class index per record. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2 * d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *W    = p; p += F * K;
    const float *b    = p; p += F;
    const float *W2   = p; p += F * C;
    const float *b2   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W + f * K;
            float bf = b[f];
            for (int j = 0; j < d; j++) {
                float acc = bf;
                if (j > 0) acc += xn[j-1] * wf[0];
                acc += xn[j] * wf[1];
                if (j+1 < d) acc += xn[j+1] * wf[2];
                conv[j * F + f] = acc > 0 ? acc : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float m = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv[j * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W2[f * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```