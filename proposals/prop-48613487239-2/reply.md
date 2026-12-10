```hypothesis
Family: label-emb (embedding-based MLP for tabular byte features).
Why: The adult task has 14 features, each quantized to 256 values. A linear model (label-linear) uses one-hot/ordinal encoding, which is high-dimensional and ignores similarities between adjacent bins (especially for ordinal features). Learning a small embedding per feature value (dimension E=4..8) captures ordinal continuity and categorical similarity, then a single ReLU hidden layer (H=64) models interactions. This reduces input dimension from ~2000 (one-hot) to 14*E=112, allowing a larger hidden layer within the same parameter budget and inference cost. The embedding lookup is a simple memory gather, keeping inference fast.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1500 without accuracy gain, the family does not justify its complexity.
```

```python
"""label-emb: Embedding MLP for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-feature embedding (256 x E) -> concatenate -> ReLU hidden (H) -> linear output (C=2).
Hyperparameters (E, H, lr, L2, epochs) chosen on last 20% of train.in (tuning split), then retrained on all train.
Weights format (little-endian):
  magic=0x454D4231 ('EMB1'), d, E, H, C (int32 each)
  embeddings: d * 256 * E float32
  W1: (d*E) * H float32, b1: H float32
  W2: H * C float32, b2: C float32
"""
import json, math, struct, sys

import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_eval(X_tr, y_tr, X_va, y_va, d, E, H, C, lr, L2, epochs, batch, rng):
    # embeddings: list of (256, E) per feature
    emb = [(rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32) for _ in range(d)]
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = emb + [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_tr.shape[0]
    t = 0
    best_acc = -1.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            emb_concat = np.concatenate([emb[j][xb[:, j]] for j in range(d)], axis=1)  # (B, d*E)
            h = np.maximum(emb_concat @ W1 + b1, 0)
            logits = h @ W2 + b2
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # backward
            gW2 = h.T @ probs + L2 * W2
            gb2 = probs.sum(0)
            gh = probs @ W2.T * (h > 0)
            gW1 = emb_concat.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            # embedding gradients
            gemb = []
            off = 0
            for j in range(d):
                g_emb_j = np.zeros_like(emb[j])
                np.add.at(g_emb_j, xb[:, j], gh[:, off:off+E])
                g_emb_j += L2 * emb[j]
                gemb.append(g_emb_j)
                off += E
            grads = gemb + [gW1, gb1, gW2, gb2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        emb_concat_va = np.concatenate([emb[j][X_va[:, j]] for j in range(d)], axis=1)
        h_va = np.maximum(emb_concat_va @ W1 + b1, 0)
        logits_va = h_va @ W2 + b2
        pred = logits_va.argmax(axis=1)
        acc = (pred == y_va).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
    return best_acc, best_params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    # Hyperparameter grid (small, chosen on tuning split)
    best_score = -1
    best_cfg = None
    best_params = None
    for E in (4, 8):
        for H in (32, 64, 128):
            for lr in (1e-3, 3e-3):
                for L2 in (1e-4, 1e-5):
                    epochs = min(50, max(10, 200000 // max(1, split)))  # ~200k samples
                    batch = 128
                    score, params = train_eval(X_tr, y_tr, X_va, y_va, d, E, H, C, lr, L2, epochs, batch, rng)
                    if score > best_score:
                        best_score = score
                        best_cfg = (E, H, lr, L2, epochs, batch)
                        best_params = params
    print(f"best tuning acc={best_score:.4f} cfg={best_cfg}", file=sys.stderr)
    # Retrain on full data with best config
    E, H, lr, L2, epochs, batch = best_cfg
    _, final_params = train_eval(X, y, X_va[:1], y_va[:1], d, E, H, C, lr, L2, epochs, batch, rng)
    emb, W1, b1, W2, b2 = final_params[0:d], final_params[d], final_params[d+1], final_params[d+2], final_params[d+3]
    # Write weights.bin
    out = struct.pack("<5i", 0x454D4231, d, E, H, C)
    for j in range(d):
        out += emb[j].astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x454D4231, d, E, H, C
 *   float32 embeddings[d][256][E]
 *   float32 W1[d*E][H], b1[H]
 *   float32 W2[H][C], b2[C]
 * No dependencies beyond libc/libm. Compile: gcc -O2 -std=c11 -ffp-contract=off -o infer infer.c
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d <= 0 || E <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * (size_t)d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, src, sizeof(float) * E);
        }
        // hidden layer: ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += concat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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