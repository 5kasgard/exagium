```hypothesis
The label-sketchnn family compresses variable-order n-gram statistics (orders 1–16) into 16 Count-Min Sketch tables (2048 buckets × 65 classes), then trains a tiny MLP (1040→64 ReLU→65) to combine the sketches and resolve collisions. It should beat Kneser-Ney by learning optimal data-dependent backoff and generalization from hash collisions. If dev accuracy ≤ 0.51, the sketch capacity or MLP size is insufficient for this dataset.
```

```python
"""label-sketchnn: Count-Min Sketch n-gram memory + tiny MLP combiner.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format: magic(0x534B4554), d, orders, buckets, C, H,
  CMS[orders][buckets][C] (float32), W1[inp][H], b1[H], W2[H][C], b2[C] (float32).
"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori for this task)
SEED = 1
BUCKETS = 2048
ORDERS = 16
HIDDEN = 64
LR = 1e-3
L2 = 1e-4
BATCH = 128
EPOCHS = 30
SMOOTH = 1.0          # add-k smoothing for CMS
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fnv1a_hash(seq, buckets):
    """FNV-1a hash of byte sequence, modulo buckets."""
    h = FNV_OFFSET
    for b in seq:
        h ^= (b + 1)
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h % buckets

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    # Load data
    X_bytes = [r for r in records(sys.argv[2])]
    y_bytes = [r[0] for r in records(sys.argv[3])]
    n = len(X_bytes)
    assert all(len(x) == d for x in X_bytes)
    assert len(y_bytes) == n

    # Build CMS tables: orders x buckets x C
    cms = np.zeros((ORDERS, BUCKETS, C), dtype=np.float32)
    for xb, yb in zip(X_bytes, y_bytes):
        for k in range(1, ORDERS + 1):
            ctx = xb[d - k:]
            h = fnv1a_hash(ctx, BUCKETS)
            cms[k - 1, h, yb] += 1.0

    # Add smoothing and convert to log-prob per bucket
    cms += SMOOTH
    cms /= cms.sum(axis=2, keepdims=True)
    np.log(cms, out=cms)  # in-place log

    # Prepare MLP training data: for each sample, concat CMS vectors for all orders
    inp_dim = ORDERS * C
    X_mlp = np.zeros((n, inp_dim), dtype=np.float32)
    y_mlp = np.array(y_bytes, dtype=np.int64)
    for i, xb in enumerate(X_bytes):
        vecs = []
        for k in range(1, ORDERS + 1):
            ctx = xb[d - k:]
            h = fnv1a_hash(ctx, BUCKETS)
            vecs.append(cms[k - 1, h])
        X_mlp[i] = np.concatenate(vecs)

    # Train MLP: inp_dim -> HIDDEN (ReLU) -> C
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (inp_dim, HIDDEN)) * math.sqrt(6.0 / inp_dim)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, targets):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(targets)), targets] -= 1.0
        return (probs / len(targets)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_mlp[idx]
            yb = y_mlp[idx]
            # Forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Backward
            g = softmax_grad(logits, yb)
            g2 = h_relu.T @ g + L2 * W2
            b2_grad = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0
            g1 = xb.T @ gh + L2 * W1
            b1_grad = gh.sum(0)
            grads = [g1, b1_grad, g2, b2_grad]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, orders, buckets, C, H
    header = struct.pack("<6i", 0x534B4554, d, ORDERS, BUCKETS, C, HIDDEN)
    # CMS: orders * buckets * C floats (little-endian float32)
    cms_bytes = cms.astype("<f4").tobytes()
    # MLP: W1[inp][H], b1[H], W2[H][C], b2[C]
    mlp_bytes = (W1.astype("<f4").tobytes() +
                 b1.astype("<f4").tobytes() +
                 W2.astype("<f4").tobytes() +
                 b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + cms_bytes + mlp_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-sketchnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes context. Output record: 1 byte class index.
 * Weights: magic 0x534B4554, d, orders, buckets, C, H,
 *          CMS[orders][buckets][C] (float32),
 *          W1[inp][H], b1[H], W2[H][C], b2[C] (float32).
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

/* FNV-1a 64-bit hash, identical to train.py */
static uint32_t fnv1a_hash(const unsigned char *seq, int len, uint32_t buckets) {
    uint64_t h = 14695981039346656037ull;
    for (int i = 0; i < len; i++) {
        h ^= (uint64_t)seq[i] + 1;
        h *= 1099511628211ull;
    }
    return (uint32_t)(h % buckets);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);

    if (nw < 24 || hd[0] != 0x534B4554) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], orders = hd[2], buckets = hd[3], C = hd[4], H = hd[5];
    if (d != 16 || orders != 16 || C != 65 || buckets != 2048 || H != 64) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    int inp_dim = orders * C;
    long expected = 24L
        + (long)orders * buckets * C * 4
        + (long)inp_dim * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *cms = (const float *)(hd + 6);
    const float *W1 = (const float *)(cms + (long)orders * buckets * C);
    const float *b1 = W1 + (long)inp_dim * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *mlp_in = malloc(sizeof(float) * inp_dim);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Build MLP input: concat CMS vectors for orders 1..16 */
        int offset = 0;
        for (int ord = 1; ord <= orders; ord++) {
            uint32_t h = fnv1a_hash(xi + d - ord, ord, buckets);
            const float *src = cms + ((long)(ord - 1) * buckets + h) * C;
            memcpy(mlp_in + offset, src, C * sizeof(float));
            offset += C;
        }

        /* MLP forward: hidden = ReLU(mlp_in @ W1 + b1) */
        for (int j = 0; j < H; j++) {
            float sum = b1[j];
            for (int ii = 0; ii < inp_dim; ii++)
                sum += mlp_in[ii] * W1[(long)ii * H + j];
            hidden[j] = sum > 0.0f ? sum : 0.0f;
        }

        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int j = 0; j < H; j++)
                sum += hidden[j] * W2[(long)j * C + c];
            logits[c] = sum;
        }

        /* argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```