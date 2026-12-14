```hypothesis
Family: label-embedmlp — learned character embeddings with positional encodings fed into a two-layer MLP.
Why: One-hot linear models (label-linear) ignore similarity between characters; n-grams (label-kn) lack generalization to unseen contexts. Shared embeddings capture character similarities, positional encodings preserve order, and a small MLP models interactions. This should beat interpolated Kneser-Ney (dev 0.5157) on this small dataset.
Failure: If dev accuracy ≤ 0.5157 or inference cost exceeds label-kn by >2×, the hypothesis is disproved.
```

```python
"""label-embedmlp: character embeddings + positional encodings + 2-layer MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid (tuned on last 20% of train.in)
SEED = 1
GRID = [
    {"E": 16, "H": 64, "lr": 1e-3},
    {"E": 16, "H": 128, "lr": 1e-3},
    {"E": 32, "H": 64, "lr": 1e-3},
    {"E": 32, "H": 128, "lr": 1e-3},
]
VAL_FRACTION = 0.2
EPOCHS_VAL = 20
EPOCHS_FULL = 50
BATCH = 64
L2 = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_mapping(class_chars):
    """Map byte value -> class index (0..C-1)."""
    m = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        m[ord(ch)] = idx
    return m

def prepare_data(card, in_path, key_path, byte_to_class):
    X_bytes = np.frombuffer(b"".join(records(in_path)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_bytes = np.array([r[0] for r in records(key_path)], dtype=np.uint8)
    X = byte_to_class[X_bytes]          # (N, 16) class indices
    y = byte_to_class[y_bytes]          # (N,) class indices
    assert (X >= 0).all() and (y >= 0).all()
    return X, y

def init_params(C, d, E, H, rng):
    # token_embeddings: (C, E)
    tok = rng.normal(0, 1/math.sqrt(E), size=(C, E)).astype(np.float32)
    # pos_embeddings: (d, E)
    pos = rng.normal(0, 1/math.sqrt(E), size=(d, E)).astype(np.float32)
    # W1: (d*E, H)
    W1 = rng.normal(0, math.sqrt(2.0/(d*E)), size=(d*E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C)
    W2 = rng.normal(0, math.sqrt(2.0/H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return tok, pos, W1, b1, W2, b2

def forward(X_idx, tok, pos, W1, b1, W2, b2):
    """X_idx: (N, d) int32 class indices. Returns logits (N, C)."""
    N, d = X_idx.shape
    # embeddings: (N, d, E)
    emb = tok[X_idx] + pos[np.newaxis, :, :]
    flat = emb.reshape(N, -1)                 # (N, d*E)
    h = flat @ W1 + b1
    h = np.maximum(h, 0, dtype=np.float32)    # ReLU
    logits = h @ W2 + b2
    return logits

def loss_and_grad(X_idx, y, tok, pos, W1, b1, W2, b2):
    N, d = X_idx.shape
    C = tok.shape[0]
    # forward
    emb = tok[X_idx] + pos[np.newaxis, :, :]   # (N, d, E)
    flat = emb.reshape(N, -1)                  # (N, d*E)
    h_pre = flat @ W1 + b1
    h = np.maximum(h_pre, 0, dtype=np.float32)
    logits = h @ W2 + b2
    # softmax + cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y]).mean()
    # grads
    dlogits = probs
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # W2, b2
    gW2 = h.T @ dlogits + L2 * W2
    gb2 = dlogits.sum(axis=0)
    # h
    dh = dlogits @ W2.T
    dh[h_pre <= 0] = 0.0
    # W1, b1
    gW1 = flat.T @ dh + L2 * W1
    gb1 = dh.sum(axis=0)
    # flat -> emb
    dflat = dh @ W1.T                          # (N, d*E)
    demb = dflat.reshape(N, d, -1)             # (N, d, E)
    # tok and pos
    gtok = np.zeros_like(tok)
    gpos = np.zeros_like(pos)
    np.add.at(gtok, X_idx, demb)
    gpos += demb.sum(axis=0)
    gtok += L2 * tok
    gpos += L2 * pos
    return loss, (gtok, gpos, gW1, gb1, gW2, gb2)

def adam_step(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9**t)
        v_hat = v / (1 - 0.999**t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def train_loop(X, y, C, d, E, H, lr, epochs, rng):
    tok, pos, W1, b1, W2, b2 = init_params(C, d, E, H, rng)
    params = [tok, pos, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    N = X.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xi, yi = X[idx], y[idx]
            _, grads = loss_and_grad(xi, yi, tok, pos, W1, b1, W2, b2)
            t += 1
            adam_step(params, grads, state, t, lr)
    return params

def evaluate(X, y, params):
    tok, pos, W1, b1, W2, b2 = params
    logits = forward(X, tok, pos, W1, b1, W2, b2)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    d = card["input"]["bytes"]
    class_chars = card["class_chars"]
    byte_to_class = build_mapping(class_chars)

    X, y = prepare_data(card, sys.argv[2], sys.argv[3], byte_to_class)
    N = X.shape[0]
    val_size = int(N * VAL_FRACTION)
    # tuning split: last 20% in file order
    X_train, X_val = X[:-val_size], X[-val_size:]
    y_train, y_val = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_cfg = None

    for cfg in GRID:
        # train on 80%
        params = train_loop(X_train, y_train, C, d, cfg["E"], cfg["H"], cfg["lr"], EPOCHS_VAL, rng)
        acc = evaluate(X_val, y_val, params)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params
            print(f"  val acc {acc:.4f} <- new best (E={cfg['E']}, H={cfg['H']}, lr={cfg['lr']})")

    # retrain on full data with best config
    rng_full = np.random.default_rng(SEED)  # fresh seed for determinism
    final_params = train_loop(X, y, C, d, best_cfg["E"], best_cfg["H"], best_cfg["lr"], EPOCHS_FULL, rng_full)

    tok, pos, W1, b1, W2, b2 = final_params
    # pack weights.bin
    # magic: 0x454D424C ('LMBE' little-endian)
    magic = 0x454D424C
    header = struct.pack("<5i", magic, d, C, best_cfg["E"], best_cfg["H"])
    # order: tok (C,E), pos (d,E), W1 (d*E,H), b1 (H), W2 (H,C), b2 (C)
    body = (
        tok.astype("<f4").tobytes() +
        pos.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (raw). Output record: 1 byte (class index). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

/* ReLU */
static inline float relu(float x) { return x > 0 ? x : 0; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];      // 16
    int C = hd[2];      // 65
    int E = hd[3];      // embedding size
    int H = hd[4];      // hidden size
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected d/C\n"); return 3; }

    /* expected weight size */
    size_t expected = 20
        + (size_t)C * E * 4
        + (size_t)d * E * 4
        + (size_t)d * E * H * 4
        + (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *tok = (const float *)(hd + 5);
    const float *pos_emb = tok + (size_t)C * E;
    const float *W1 = pos_emb + (size_t)d * E;
    const float *b1 = W1 + (size_t)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute byte->class mapping (same as train) */
    static const char class_chars[] = {
        '\n',' ','!','$', '&', '\'', ',', '-', '.', '3', ':', ';', '?',
        'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
        'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z'
    };
    int byte_to_class[256];
    for (int i = 0; i < 256; i++) byte_to_class[i] = -1;
    for (int i = 0; i < 65; i++) byte_to_class[(unsigned char)class_chars[i]] = i;

    float *emb = malloc((size_t)d * E * sizeof(float));
    float *h = malloc((size_t)H * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* embed each byte */
        for (int j = 0; j < d; j++) {
            int cls = byte_to_class[xi[j]];
            if (cls < 0) { fprintf(stderr, "unknown byte %d at pos %d\n", xi[j], j); return 3; }
            const float *t = tok + (size_t)cls * E;
            const float *p = pos_emb + (size_t)j * E;
            float *out = emb + (size_t)j * E;
            for (int e = 0; e < E; e++) out[e] = t[e] + p[e];
        }

        /* first layer: ReLU(emb_flat * W1 + b1) */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d*E; v++) sum += emb[v] * W1[(size_t)v * H + u];
            h[u] = relu(sum);
        }

        /* output layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(size_t)u * C + c];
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