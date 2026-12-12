```hypothesis
Position-specific embedding feedforward network (label-embed): each of the 16 context positions has its own 256×D embedding table; concatenated embeddings feed a ReLU hidden layer of size H, then a 65-class output layer. This captures distributed character similarities and positional patterns better than one-hot linear models, while remaining faster and smaller than RNNs. If dev accuracy does not exceed 0.5157 (Kneser-Ney) or inference cost exceeds label-linear by >2×, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen after tuning on the last 20% of train.in)
SEED = 1
D = 16          # embedding dimension per position
H = 128         # hidden layer size
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS_TUNE = 5
EPOCHS_FULL = 30
SAMPLES_PER_EPOCH = 600000  # for epoch count ceiling

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, D, H, C, rng):
    # embeddings: d * 256 * D
    emb = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    # W1: H x (d*D)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (H, d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: C x H
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (C, H))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2

def forward(emb, W1, b1, W2, b2, X):
    # X: (n, d) uint8
    n, d = X.shape
    # gather embeddings
    flat = np.empty((n, d * D), np.float32)
    for j in range(d):
        flat[:, j*D:(j+1)*D] = emb[j, X[:, j]]
    # hidden
    h = flat @ W1.T + b1
    np.maximum(h, 0, out=h)  # ReLU in-place
    # output
    logits = h @ W2.T + b2
    return logits, flat, h

def loss_grad(logits, y):
    # logits: (n, C), y: (n,)
    n = logits.shape[0]
    max_log = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_log)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    return probs.astype(np.float32)

def backward(grad_out, flat, h, W2, emb, X, d, D, H, C, L2):
    # grad_out: (n, C)
    n = grad_out.shape[0]
    # grad W2, b2
    gW2 = grad_out.T @ h + L2 * W2
    gb2 = grad_out.sum(axis=0)
    # grad hidden
    gh = grad_out @ W2
    gh[h <= 0] = 0.0  # ReLU derivative
    # grad W1, b1
    gW1 = gh.T @ flat + L2 * W1
    gb1 = gh.sum(axis=0)
    # grad embeddings
    gflat = gh @ W1  # (n, d*D)
    gemb = np.zeros_like(emb)
    for j in range(d):
        idx = X[:, j]
        np.add.at(gemb[j], idx, gflat[:, j*D:(j+1)*D])
    gemb += L2 * emb
    return gemb, gW1, gb1, gW2, gb2

def adam_update(params, grads, state, t, lr):
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * gr
        v *= 0.999; v += 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def train_loop(emb, W1, b1, W2, b2, X, y, epochs, batch, lr, rng):
    n = X.shape[0]
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            logits, flat, h = forward(emb, W1, b1, W2, b2, xb)
            grad_out = loss_grad(logits, yb)
            gemb, gW1, gb1, gW2, gb2 = backward(grad_out, flat, h, W2, emb, xb,
                                                d, D, H, C, L2)
            grads = [gemb, gW1, gb1, gW2, gb2]
            t += 1
            adam_update(params, grads, state, t, lr)

def evaluate(emb, W1, b1, W2, b2, X, y, batch=1024):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, batch):
        xb, yb = X[s:s+batch], y[s:s+batch]
        logits, _, _ = forward(emb, W1, b1, W2, b2, xb)
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    global d, C
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    # Hyperparameter grid (small, deterministic)
    grid = [
        {"D": 16, "H": 128, "LR": 1e-3},
    ]
    best_acc = -1
    best_cfg = None
    rng_base = np.random.default_rng(SEED)

    for cfg in grid:
        global D, H, LR
        D, H, LR = cfg["D"], cfg["H"], cfg["LR"]
        rng = np.random.default_rng(rng_base.integers(2**32))
        emb, W1, b1, W2, b2 = init_params(d, D, H, C, rng)
        train_loop(emb, W1, b1, W2, b2, X_train, y_train, EPOCHS_TUNE, BATCH, LR, rng)
        acc = evaluate(emb, W1, b1, W2, b2, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg

    # Retrain on full data with best config
    D, H, LR = best_cfg["D"], best_cfg["H"], best_cfg["LR"]
    rng = np.random.default_rng(rng_base.integers(2**32))
    emb, W1, b1, W2, b2 = init_params(d, D, H, C, rng)
    train_loop(emb, W1, b1, W2, b2, X, y, EPOCHS_FULL, BATCH, LR, rng)

    # Pack weights.bin
    # magic: 0x454D4245 ("EMBE" little-endian)
    magic = 0x454D4245
    header = struct.pack("<5i", magic, d, D, H, C)
    # embeddings: d * 256 * D floats (row-major: position, byte, dim)
    emb_bytes = emb.astype("<f4").tobytes()
    # W1: H x (d*D)
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    # W2: C x H
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: feedforward net with position-specific embeddings.
 * weights.bin format:
 *   int32 magic=0x454D4245, d, D, H, C
 *   float emb[d][256][D]
 *   float W1[H][d*D]
 *   float b1[H]
 *   float W2[C][H]
 *   float b2[C]
 * ./infer weights.bin in.rec N  -> writes N records (4-byte len + 1 byte class) to stdout.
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
    if (nw < 20 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20L
        + 4L * d * 256 * D
        + 4L * H * d * D
        + 4L * H
        + 4L * C * H
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * D;
    const float *b1 = W1 + (long)H * d * D;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *concat = malloc(sizeof(float) * d * D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(concat + j * D, e, D * sizeof(float));
        }

        // hidden = ReLU(concat * W1^T + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + (long)h * d * D;
            for (int k = 0; k < d * D; k++) sum += concat[k] * w[k];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden * W2^T + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            const float *w = W2 + (long)c * H;
            for (int h = 0; h < H; h++) sum += hidden[h] * w[h];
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