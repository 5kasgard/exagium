```hypothesis
Family: label-hashngram. It extracts all n-grams (1..4) from the 16-byte context, hashes them into a fixed-size feature vector (feature hashing), and feeds that into a small MLP (or linear layer). This captures n-gram statistics like Kneser-Ney but learns a discriminative classifier on top, and feature hashing keeps inference fast and memory low. If dev accuracy does not exceed 0.5157 (label-kn) or is not competitive with label-gbdt at lower CPU cost, the approach fails.
```

```python
"""label-hashngram: feature-hashed n-grams (1..4) + small MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid (tuned on last 20% of train.in)
GRID = {
    'D': [1024, 2048, 4096],
    'H': [0, 64, 128],
    'lr': [1e-3, 3e-3],
    'L2': [1e-4, 1e-5],
}
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAX_N = 4  # maximum n-gram length
FNV_OFFSET = 2166136261
FNV_PRIME = 16777619

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_ngram(ngram_bytes, n, D):
    """FNV-1a hash, returns bucket index in [0, D-1]."""
    h = FNV_OFFSET
    for b in ngram_bytes:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    h ^= n * 0x9E3779B9
    return h % D

def extract_features(X, D):
    """X: (N, 16) uint8. Returns (N, D) float32 feature matrix."""
    N = X.shape[0]
    feats = np.zeros((N, D), dtype=np.float32)
    for i in range(N):
        ctx = X[i]
        for n in range(1, MAX_N + 1):
            for start in range(0, 16 - n + 1):
                bucket = hash_ngram(ctx[start:start+n], n, D)
                feats[i, bucket] += 1.0
    return feats

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) int. Returns gradient wrt logits (B, C)."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def train_model(X_tr, y_tr, X_val, y_val, D, H, lr, L2, rng):
    C = 65
    n_tr = X_tr.shape[0]
    if H:
        W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            if H:
                a = xb @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
                g = softmax_cross_entropy_grad(logits, yb)
                gh = g @ W2.T
                gh[a <= 0] = 0.0
                grads = [xb.T @ gh + L2 * W1, gh.sum(0),
                         h.T @ g + L2 * W2, g.sum(0)]
            else:
                logits = xb @ W + b
                g = softmax_cross_entropy_grad(logits, yb)
                grads = [xb.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        if H:
            a = X_val @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
        else:
            logits = X_val @ W + b
        pred = logits.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_raw.shape[0]
    split = int(0.8 * N)
    X_train, X_val = X_raw[:split], X_raw[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_overall = None
    best_score = -1.0
    best_cfg = None

    for D in GRID['D']:
        print(f"D={D}: extracting features...", file=sys.stderr)
        Xtr_feat = extract_features(X_train, D)
        Xval_feat = extract_features(X_val, D)
        for H in GRID['H']:
            for lr in GRID['lr']:
                for L2 in GRID['L2']:
                    cfg = (D, H, lr, L2)
                    print(f"  trying {cfg}", file=sys.stderr)
                    params, val_acc = train_model(Xtr_feat, y_train, Xval_feat, y_val, D, H, lr, L2, rng)
                    if val_acc > best_score:
                        best_score = val_acc
                        best_cfg = cfg
                        best_overall = params
                    print(f"    val_acc={val_acc:.4f}", file=sys.stderr)

    print(f"Best config: {best_cfg} with val_acc={best_score:.4f}", file=sys.stderr)
    # Retrain on full data
    D, H, lr, L2 = best_cfg
    X_full_feat = extract_features(X_raw, D)
    rng_full = np.random.default_rng(SEED)  # reset seed for reproducibility
    final_params, _ = train_model(X_full_feat, y, X_full_feat, y, D, H, lr, L2, rng_full)

    # Pack weights.bin
    # Format: magic, d, H, C, D, MAX_N, then weights
    magic = 0x484E4748  # 'HNGH'
    header = struct.pack("<6i", magic, d, H, C, D, MAX_N)
    out = bytearray(header)
    if H:
        W1, b1, W2, b2 = final_params
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        W, b = final_params
        out += W.astype("<f4").tobytes()
        out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-hashngram infer: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define FNV_OFFSET 2166136261u
#define FNV_PRIME 16777619u
#define MAX_N 4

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

static uint32_t hash_ngram(const unsigned char *data, int len, uint32_t D) {
    uint32_t h = FNV_OFFSET;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= FNV_PRIME;
    }
    h ^= (uint32_t)len * 0x9E3779B9u;
    return h % D;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x484E4748) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], D = hd[4], max_n = hd[5];
    if (d != 16 || max_n != MAX_N || C != 65 || D == 0) { fprintf(stderr, "bad header\n"); return 3; }
    const float *p = (const float *)(hd + 6);
    size_t expected = 0;
    if (H) {
        expected = (size_t)D * H + H + (size_t)H * C + C;
    } else {
        expected = (size_t)D * C + C;
    }
    if (nw != 24 + 4 * expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = p, *b1, *W2, *b2, *W, *b;
    if (H) {
        b1 = W1 + (size_t)D * H;
        W2 = b1 + H;
        b2 = W2 + (size_t)H * C;
    } else {
        W = p;
        b = W + (size_t)D * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = calloc(D, sizeof(float));
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float *logits = malloc(C * sizeof(float));
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(feat, 0, D * sizeof(float));
        for (int n = 1; n <= MAX_N; n++) {
            for (int start = 0; start <= 16 - n; start++) {
                uint32_t bucket = hash_ngram(xi + start, n, D);
                feat[bucket] += 1.0f;
            }
        }
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < D; j++) sum += feat[j] * W1[(size_t)j * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b[c];
                for (int j = 0; j < D; j++) sum += feat[j] * W[(size_t)j * C + c];
                logits[c] = sum;
            }
        }
        best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```