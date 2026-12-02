```hypothesis
Family: label-embmlp — per-position byte embeddings (dimension D) concatenated and fed to a 1-hidden-layer ReLU MLP (size H) with a 65-way softmax.  
Why: The 16-byte context has strong positional interactions; one-hot linear models (label-linear) need 16×256×65 weights to capture them, while embeddings factorize this to 16×256×D + 16×D×H + H×65, allowing richer cross-position features at lower parameter cost.  
Failure signal: dev accuracy ≤ 0.3375 (label-linear) or inference cost (ns/item) ≥ label-linear's 665 ns.
```

```python
"""label-embmlp: per-position embeddings + 1-hidden-layer ReLU MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters (D, H) chosen on last 20% of train.in (tuning split), then retrained on all train.
Exported weights: magic 0x454D424D, int32 d,D,H,C; float32 emb[d][256][D], W1[d*D][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Grid for tuning split
D_GRID = [8, 16, 32]
H_GRID = [32, 64, 128]
TUNE_EPOCHS = 10  # fewer epochs for grid search


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, Z, y, C):
    """params: (emb, W1, b1, W2, b2) or (emb, W1, b1) if H=0"""
    emb, W1, b1 = params[0], params[1], params[2]
    n = Z.shape[0]
    # Z is (n, d) uint8 indices
    # Embedding lookup: for each position j, add emb[j, Z[:, j], :]
    d, D = emb.shape[0], emb.shape[2]
    X = np.zeros((n, d * D), np.float32)
    for j in range(d):
        X[:, j*D:(j+1)*D] = emb[j, Z[:, j]]
    if len(params) == 5:
        W2, b2 = params[3], params[4]
        h = np.maximum(X @ W1 + b1, 0)
        scores = h @ W2 + b2
    else:
        scores = X @ W1 + b1
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def train_split(X, y, d, C, D, H, epochs, rng):
    n, k = X.shape[0], d * D
    # init
    emb = (rng.uniform(-1, 1, (d, 256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        params = [emb, W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            # forward
            Xemb = np.zeros((len(idx), k), np.float32)
            for j in range(d):
                Xemb[:, j*D:(j+1)*D] = emb[j, z[:, j]]
            if H:
                a = Xemb @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = Xemb @ W1 + b1
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)
            # backward
            if H:
                g2 = probs.astype(np.float32)
                gh = (g2 @ W2.T) * (a > 0)
                grads = [
                    np.zeros_like(emb),
                    Xemb.T @ gh + L2 * W1,
                    gh.sum(0),
                    h.T @ g2 + L2 * W2,
                    g2.sum(0)
                ]
                # embedding gradients
                for j in range(d):
                    np.add.at(grads[0][j], z[:, j], gh[:, j*D:(j+1)*D])
            else:
                g = probs.astype(np.float32)
                grads = [
                    np.zeros_like(emb),
                    Xemb.T @ g + L2 * W1,
                    g.sum(0)
                ]
                for j in range(d):
                    np.add.at(grads[0][j], z[:, j], g[:, j*D:(j+1)*D])
            # Adam update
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_DH = -1, None, None
    for D in D_GRID:
        for H in H_GRID:
            params = train_split(X_train, y_train, d, C, D, H, TUNE_EPOCHS, rng)
            acc = accuracy(params, X_tune, y_tune, C)
            if acc > best_acc:
                best_acc, best_params, best_DH = acc, params, (D, H)
    print(f"Tuning best: D={best_DH[0]}, H={best_DH[1]}, acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best hyperparameters
    D, H = best_DH
    final_params = train_split(X, y, d, C, D, H, MAX_EPOCHS, rng)

    # Pack weights
    emb, W1, b1 = final_params[0], final_params[1], final_params[2]
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<5i", magic, d, D, H, C)
    out = header + emb.astype("<f4").tobytes() + W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        W2, b2 = final_params[3], final_params[4]
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x454D424D, int32 d,D,H,C; float32 emb[d][256][D], W1[d*D][H], b1[H], (W2[H][C], b2[C] if H>0). */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long k_emb = (long)d * 256 * D;
    long k_W1 = (long)d * D * H;
    long k_b1 = H;
    long k_W2 = (long)H * C;
    long k_b2 = C;
    long expected = 20 + 4L * (k_emb + k_W1 + k_b1 + (H ? k_W2 + k_b2 : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + k_emb;
    const float *b1 = W1 + k_W1;
    const float *W2 = b1 + k_b1;
    const float *b2 = W2 + k_W2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xemb = malloc(sizeof(float) * d * D);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(xemb + j * D, e, sizeof(float) * D);
        }

        if (H) {
            // hidden layer: ReLU(xemb @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int m = 0; m < d * D; m++) sum += xemb[m] * W1[(long)m * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                scores[c] = sum;
            }
        } else {
            // linear: xemb @ W1 + b1  (W1 shape [d*D, C], b1[C])
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int m = 0; m < d * D; m++) sum += xemb[m] * W1[(long)m * C + c];
                scores[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```