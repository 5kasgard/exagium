```hypothesis
Family: label-embed2l (two-layer MLP with per-position byte embeddings).
Why: Character prediction benefits from learned similarities between bytes (e.g., vowels cluster). One-hot linear models (label-linear) cannot share statistical strength across byte values; a low-rank embedding layer per position captures this while keeping inference fast. Two ReLU layers add non-linear interactions between positions. This should beat Kneser-Ney (0.5157) by generalising better on rare n-grams, while staying far cheaper than GBDT/kNN.
Failure signal: If dev accuracy ≤ 0.51 or inference cost > 20k Ir/item, the family does not meet the goal.
```

```python
"""label-embed2l: two-layer MLP with per-position embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Architecture: 16 positions × 256 values → embedding dim D=8 → concat (128) → ReLU(64) → ReLU(32) → 65 logits.
Hyper-parameters (lr, L2) chosen on last 20% of train.in (tuning split), then retrained on all train.
Weights format (little-endian):
  magic=0x4C454D42, d=16, D, H1, H2, C=65 (6×int32)
  embed[d][256][D] (float32), W1[128][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C] (all float32)."""
import json, math, struct, sys

import numpy as np

# Fixed architecture
D, H1, H2 = 8, 64, 32
SEED = 1
BATCH = 64
MAX_EPOCHS_GRID = 5
MAX_EPOCHS_FULL = 20
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-5]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y):
    emb, W1, b1, W2, b2, W3, b3 = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        xb = X[s:s + 1024]
        yb = y[s:s + 1024]
        # embed lookup
        flat_idx = xb + np.arange(16) * 256  # (b,16)
        e = emb[flat_idx].reshape(len(xb), -1)  # (b,128)
        h1 = np.maximum(e @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        logits = h2 @ W3 + b3
        pred = logits.argmax(1)
        correct += (pred == yb).sum()
    return correct / n


def train_loop(params, state, X, y, lr, l2, rng, epochs):
    emb, W1, b1, W2, b2, W3, b3 = params
    m_emb, v_emb, m_W1, v_W1, m_b1, v_b1, m_W2, v_W2, m_b2, v_b2, m_W3, v_W3, m_b3, v_b3 = state
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(xb)
            # forward
            flat_idx = xb + np.arange(16) * 256
            e = emb[flat_idx].reshape(bsz, -1)  # (b,128)
            a1 = e @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3
            # softmax + cross-entropy gradient
            logits -= logits.max(1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # dL/dlogits
            # backward
            dW3 = h2.T @ probs + l2 * W3
            db3 = probs.sum(0)
            dh2 = probs @ W3.T
            dh2[a2 <= 0] = 0
            dW2 = h1.T @ dh2 + l2 * W2
            db2 = dh2.sum(0)
            dh1 = dh2 @ W2.T
            dh1[a1 <= 0] = 0
            dW1 = e.T @ dh1 + l2 * W1
            db1 = dh1.sum(0)
            # embedding gradients: scatter-add
            demb = np.zeros_like(emb)
            de_flat = (dh1 @ W1.T).reshape(bsz, 16, D)
            np.add.at(demb, flat_idx, de_flat)
            demb += l2 * emb
            # Adam updates
            t += 1
            beta1, beta2 = 0.9, 0.999
            for param, grad, m, v in [
                (emb, demb, m_emb, v_emb),
                (W1, dW1, m_W1, v_W1),
                (b1, db1, m_b1, v_b1),
                (W2, dW2, m_W2, v_W2),
                (b2, db2, m_b2, v_b2),
                (W3, dW3, m_W3, v_W3),
                (b3, db3, m_b3, v_b3),
            ]:
                m *= beta1
                m += (1 - beta1) * grad
                v *= beta2
                v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params, state


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X.shape[1] == 16 and C == 65

    # split tuning (last 20%)
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tu, y_tu = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params, best_state = -1, None, None, None

    for lr in LR_GRID:
        for l2 in L2_GRID:
            # init
            emb = (rng.normal(0, 0.01, (16 * 256, D))).astype(np.float32)
            W1 = (rng.normal(0, math.sqrt(2.0 / 128), (128, H1))).astype(np.float32)
            b1 = np.zeros(H1, np.float32)
            W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
            b2 = np.zeros(H2, np.float32)
            W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
            b3 = np.zeros(C, np.float32)
            params = (emb, W1, b1, W2, b2, W3, b3)
            state = tuple((np.zeros_like(p), np.zeros_like(p)) for p in params)
            # train on tuning split
            params, state = train_loop(params, state, X_tr, y_tr, lr, l2, rng, MAX_EPOCHS_GRID)
            acc = accuracy(params, X_tu, y_tu)
            if acc > best_acc:
                best_acc, best_cfg = acc, (lr, l2)
                best_params = tuple(p.copy() for p in params)
                best_state = tuple((m.copy(), v.copy()) for m, v in state)

    # retrain on full data with best config
    lr, l2 = best_cfg
    params, state = train_loop(best_params, best_state, X, y, lr, l2, rng, MAX_EPOCHS_FULL)

    # pack weights
    emb, W1, b1, W2, b2, W3, b3 = params
    out = struct.pack("<6i", 0x4C454D42, 16, D, H1, H2, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed2l inference: ./infer weights.bin in.rec N
 * Each input record = 16 bytes. Output = 1 byte (class index 0..64).
 * Weights format: see train.py. */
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
    if (nw < 24 || hd[0] != 0x4C454D42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || D <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t emb_sz = (size_t)d * 256 * D;
    size_t w1_sz = (size_t)d * D * H1;
    size_t w2_sz = (size_t)H1 * H2;
    size_t w3_sz = (size_t)H2 * C;
    long expected = 24 + 4L * (emb_sz + w1_sz + H1 + w2_sz + H2 + w3_sz + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + emb_sz;
    const float *b1 = W1 + w1_sz;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + w2_sz;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + w3_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *e_concat = malloc(sizeof(float) * d * D);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* embedding concat */
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((size_t)j * 256 + xi[j]) * D;
            float *dst = e_concat + j * D;
            memcpy(dst, src, D * sizeof(float));
        }

        /* layer 1: 128 -> H1 */
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * D; v++) sum += e_concat[v] * W1[(size_t)v * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        /* layer 2: H1 -> H2 */
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(size_t)v * H2 + u];
            h2[u] = sum > 0.0f ? sum : 0.0f;
        }

        /* output: H2 -> C */
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[(size_t)u * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```