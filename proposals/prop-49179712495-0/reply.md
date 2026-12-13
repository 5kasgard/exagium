```hypothesis
Family: label-embed (per-pixel learned embeddings + optional tiny ReLU layer).
Why: Optdigits pixels are ordinal 0..16; using 17-category embeddings instead of 256-byte tables cuts memory/compute ~15x while capturing non-linearities. A small hidden layer (H=4..8) should beat linear accuracy at lower cost.
Failure: If dev accuracy ≤ label-linear (0.9613) or Ir/item ≥ label-linear (5058), the family does not improve.
```

```python
"""label-embed: per-pixel 17-category embeddings + optional 1-hidden-layer ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Chooses hidden size H on last 20% of train.in (tuning split), then trains on all train."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_H = [0, 4, 8, 12, 16]  # hidden sizes to try on tuning split
MAGIC = 0x454D4245  # 'EMBE' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def one_hot_matrix(X, d, num_vals=17):
    """X: (n, d) uint8, returns (n, d*num_vals) float32 one-hot concatenation."""
    n = X.shape[0]
    Z = np.zeros((n, d * num_vals), dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        base = j * num_vals
        Z[np.arange(n), base + vals] = 1.0
    return Z


def train_eval(Z_tr, y_tr, Z_val, y_val, H, C, rng):
    n, k = Z_tr.shape
    W = H if H else C
    # init
    scale1 = math.sqrt(6.0 / k)
    W1 = (rng.uniform(-1, 1, (k, W)) * scale1).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        scale2 = math.sqrt(6.0 / H)
        W2 = (rng.uniform(-1, 1, (H, C)) * scale2).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            # forward
            a = z @ W1 + b1
            if H:
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = a
            # softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            if H:
                grad_W2 = h.T @ g + L2 * W2
                grad_b2 = g.sum(0)
                gh = g @ W2.T
                gh *= (a > 0)
                grad_W1 = z.T @ gh + L2 * W1
                grad_b1 = gh.sum(0)
                grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grad_W1 = z.T @ g + L2 * W1
                grad_b1 = g.sum(0)
                grads = [grad_W1, grad_b1]
            # adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    a = Z_val @ W1 + b1
    if H:
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        logits = a
    preds = logits.argmax(axis=1)
    acc = (preds == y_val).mean()
    return acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = card["input"]["bytes"], card["classes"]
    n = len(X)
    split = int(n * 0.8)
    # tuning split: last 20%
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    Z_tr = one_hot_matrix(X_tr, d)
    Z_val = one_hot_matrix(X_val, d)

    base_rng = np.random.default_rng(SEED)
    best_H, best_acc, best_params = 0, -1.0, None
    for H in CANDIDATE_H:
        # each candidate gets a deterministic sub-seed
        rng = np.random.default_rng(SEED + H)
        acc, params = train_eval(Z_tr, y_tr, Z_val, y_val, H, C, rng)
        if acc > best_acc:
            best_acc, best_H, best_params = acc, H, params

    # retrain on full data with best_H
    Z_full = one_hot_matrix(X, d)
    rng = np.random.default_rng(SEED + best_H)
    _, final_params = train_eval(Z_full, y, Z_full, y, best_H, C, rng)  # validation not used, but function returns params
    W1, b1 = final_params[0], final_params[1]
    if best_H:
        W2, b2 = final_params[2], final_params[3]
    else:
        W2, b2 = None, None

    # export weights
    W = best_H if best_H else C
    # embeddings: for each feature j (0..d-1), each value v (0..16), W floats
    # W1 shape is (d*17, W). We need to write as (d, 17, W) in order j, v, w.
    emb = W1.reshape(d, 17, W).astype("<f4")
    out = struct.pack("<4i", MAGIC, d, best_H, C)
    out += emb.tobytes()
    out += b1.astype("<f4").tobytes()
    if best_H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixel counts 0..16). Output: one byte class (0..9).
 * Weights format: magic(0x454D4245), d, H, C (int32 each);
 *   embeddings[d][17][W] (float32, W = H?H:C), b1[W];
 *   if H>0: W2[H][C], b2[C] (all float32, little-endian). */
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
    if (nw < 16 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (d != 64 || C < 1 || C > 256 || H < 0 || H > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 17 * W + W + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *b1 = emb + (long)d * 17 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)malloc(sizeof(float) * W);
    float *sc = (float *)malloc(sizeof(float) * C);
    if (!acc || !sc) { fprintf(stderr, "oom\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // accumulate embeddings
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (v > 16) { fprintf(stderr, "item %ld feature %d value %u > 16\n", i, j, v); return 3; }
            const float *e = emb + ((long)j * 17 + v) * W;
            for (int w = 0; w < W; w++) acc[w] += e[w];
        }
        if (H) {
            for (int c = 0; c < C; c++) sc[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                const float *w2 = W2 + (long)u * C;
                for (int c = 0; c < C; c++) sc[c] += h * w2[c];
            }
        } else {
            for (int c = 0; c < C; c++) sc[c] = acc[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```