```hypothesis
Family: label-embmlp (shared byte embeddings + positional embeddings + one ReLU layer).
Why: Character-level language modeling benefits from dense representations of bytes and position.
     A small embedding (E=8) per byte, added to learned positional embeddings, concatenated over 16 positions
     (128-d), then a single hidden layer (H=64) and softmax, captures local n-gram statistics and
     longer-range positional patterns more efficiently than one-hot linear (label-linear) and with far
     fewer parameters than Kneser-Ney. Training uses the same Adam recipe as label-linear but on the
     embedded representation. Inference is a few hundred FLOPs/item.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or instructions/item > 20000, the family does not
     meet the goal.
```

```python
"""label-embmlp: shared byte embeddings + positional embeddings + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  int32 magic=0x454D424C ('EMBL'), d=16, E, H, C=65
  float32 emb[256*E]          (shared byte embeddings)
  float32 pos_emb[d*E]        (positional embeddings)
  float32 W1[(d*E)*H]         (input->hidden)
  float32 b1[H]
  float32 W2[H*C]             (hidden->output)
  float32 b2[C]
"""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train)
GRID = [
    {"E": 4, "H": 32, "LR": 1e-3},
    {"E": 4, "H": 64, "LR": 1e-3},
    {"E": 8, "H": 32, "LR": 1e-3},
    {"E": 8, "H": 64, "LR": 1e-3},
    {"E": 8, "H": 64, "LR": 3e-3},
]
SEED = 1
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, Z, y, C):
    W1, b1, W2, b2 = params
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_one(X, y, C, E, H, LR, epochs, rng):
    n, d = X.shape
    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    pos_emb = (rng.uniform(-1, 1, (d, E)) * math.sqrt(6.0 / d)).astype(np.float32)
    in_dim = d * E
    W1 = (rng.uniform(-1, 1, (in_dim, H)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, pos_emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def build_Z(X_batch):
        # X_batch: (m, d) uint8
        m = X_batch.shape[0]
        Z = np.zeros((m, in_dim), np.float32)
        for j in range(d):
            Z[:, j*E:(j+1)*E] = emb[X_batch[:, j]] + pos_emb[j]
        return Z

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            Z = build_Z(xb)
            a = Z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yb)  # (m, C)

            # Gradients
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T * (a > 0)  # (m, H)
            grad_W1 = Z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            gZ = gh @ W1.T  # (m, d*E)

            # Embedding gradients
            grad_emb = np.zeros_like(emb)
            grad_pos_emb = np.zeros_like(pos_emb)
            for j in range(d):
                slice_j = slice(j*E, (j+1)*E)
                gZ_j = gZ[:, slice_j]
                np.add.at(grad_emb, xb[:, j], gZ_j)
                grad_pos_emb[j] += gZ_j.sum(axis=0)

            grads = [grad_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return params


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n_all = len(X_all)

    # Split: last 20% for tuning
    split = int(0.8 * n_all)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_cfg = None

    for cfg in GRID:
        E, H, LR = cfg["E"], cfg["H"], cfg["LR"]
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
        params = train_one(X_train, y_train, C, E, H, LR, epochs, rng)
        # Build Z for tune
        emb, pos_emb, W1, b1, W2, b2 = params
        in_dim = d * E
        Z_tune = np.zeros((len(X_tune), in_dim), np.float32)
        for j in range(d):
            Z_tune[:, j*E:(j+1)*E] = emb[X_tune[:, j]] + pos_emb[j]
        acc = accuracy((W1, b1, W2, b2), Z_tune, y_tune, C)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_cfg = cfg

    print(f"Best config: {best_cfg}, tune acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    E, H, LR = best_cfg["E"], best_cfg["H"], best_cfg["LR"]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    rng = np.random.default_rng(SEED)
    final_params = train_one(X_all, y_all, C, E, H, LR, epochs, rng)
    emb, pos_emb, W1, b1, W2, b2 = final_params

    # Write weights
    magic = 0x454D424C  # 'EMBL'
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424C, d=16, E, H, C=65
 *   float emb[256*E], pos_emb[d*E], W1[(d*E)*H], b1[H], W2[H*C], b2[C]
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (256L * E + d * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *pos_emb = emb + 256 * E;
    const float *W1 = pos_emb + d * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    float *zin = malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build zin = concat_j (emb[xi[j]] + pos_emb[j])
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            const float *pe = pos_emb + (long)j * E;
            float *zj = zin + (long)j * E;
            for (int k = 0; k < E; k++) zj[k] = e[k] + pe[k];
        }

        // Hidden layer: ReLU(zin @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + (long)h; // W1 is (d*E) x H, column-major? No, row-major: W1[(d*E)*H], so W1[zin_idx * H + h]
            for (int z = 0; z < d * E; z++) sum += zin[z] * w[z * H];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output scores: hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```