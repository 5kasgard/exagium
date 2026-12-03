```hypothesis
Family: label-hashngram (hashed character n-gram embeddings with linear output).
Why: Character n-grams capture local context efficiently; hashing avoids vocabulary blowup and works well for small data (fastText style). Linear top keeps inference fast (O(D * ngrams + D*C)).
Failure: If dev accuracy <= 0.5157 (Kneser-Ney) or instructions/item > 20000.
```

```python
"""label-hashngram: hashed character n-gram embeddings + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all."""
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
GRID = [
    {"B": 262144, "D": 32, "max_n": 4, "lr": 0.01, "epochs": 20, "batch": 64, "L2": 1e-4},
    {"B": 262144, "D": 64, "max_n": 4, "lr": 0.01, "epochs": 20, "batch": 64, "L2": 1e-4},
    {"B": 524288, "D": 32, "max_n": 4, "lr": 0.01, "epochs": 20, "batch": 64, "L2": 1e-4},
    {"B": 262144, "D": 32, "max_n": 5, "lr": 0.01, "epochs": 20, "batch": 64, "L2": 1e-4},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fnv1a_64(buf):
    h = 0xcbf29ce484222325
    for b in buf:
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h

def get_buckets(seq, B, max_n):
    """Return list of bucket indices for all n-grams (1..max_n) in seq."""
    buckets = []
    d = len(seq)
    for i in range(d):
        for L in range(1, max_n + 1):
            if i + L <= d:
                h = fnv1a_64(seq[i:i+L])
                buckets.append(h % B)
    return buckets

def train_eval(X, y, buckets_list, C, hp, rng, tune_idx=None):
    """Train on given indices, evaluate on tune_idx if provided. Return (acc, model_dict)."""
    B, D, max_n, lr, epochs, batch, L2 = hp["B"], hp["D"], hp["max_n"], hp["lr"], hp["epochs"], hp["batch"], hp["L2"]
    n = len(X)
    if tune_idx is not None:
        train_idx = np.setdiff1d(np.arange(n), tune_idx)
    else:
        train_idx = np.arange(n)
    n_train = len(train_idx)

    # Initialize parameters
    E = rng.normal(0, 1.0 / math.sqrt(D), size=(B, D)).astype(np.float32)
    W = rng.normal(0, 1.0 / math.sqrt(D), size=(D, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    mE, vE = np.zeros_like(E), np.zeros_like(E)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, batch):
            idx = train_idx[order[s:s+batch]]
            bs = len(idx)
            # Gather all buckets and example indices for this batch
            all_buckets = []
            ex_indices = []
            for ex_i, ex_idx in enumerate(idx):
                for bkt in buckets_list[ex_idx]:
                    all_buckets.append(bkt)
                    ex_indices.append(ex_i)
            if not all_buckets:
                continue
            all_buckets = np.array(all_buckets, dtype=np.int64)
            ex_indices = np.array(ex_indices, dtype=np.int64)

            # Forward: compute summed embeddings per example
            s_vec = np.zeros((bs, D), dtype=np.float32)
            np.add.at(s_vec, ex_indices, E[all_buckets])

            # Scores and softmax
            scores = s_vec @ W + b  # (bs, C)
            max_sc = scores.max(axis=1, keepdims=True)
            exp_sc = np.exp(scores - max_sc)
            probs = exp_sc / exp_sc.sum(axis=1, keepdims=True)

            # Gradient w.r.t scores
            yy = y[idx]
            probs[np.arange(bs), yy] -= 1.0
            dscores = probs / bs  # (bs, C)

            # Gradients for W, b
            grad_W = s_vec.T @ dscores + L2 * W
            grad_b = dscores.sum(axis=0) + L2 * b

            # Gradient w.r.t summed embeddings
            d_s = dscores @ W.T  # (bs, D)

            # Distribute d_s to buckets (sparse)
            unique_buckets, inverse = np.unique(all_buckets, return_inverse=True)
            grad_E_unique = np.zeros((len(unique_buckets), D), dtype=np.float32)
            np.add.at(grad_E_unique, inverse, d_s[ex_indices])
            grad_E_unique += L2 * E[unique_buckets]

            # Adam updates
            t += 1
            # Update E (only unique buckets)
            m = mE[unique_buckets]
            v = vE[unique_buckets]
            m *= beta1; m += (1 - beta1) * grad_E_unique
            v *= beta2; v += (1 - beta2) * grad_E_unique * grad_E_unique
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            E[unique_buckets] -= lr * m_hat / (np.sqrt(v_hat) + eps)
            mE[unique_buckets] = m
            vE[unique_buckets] = v

            # Update W
            mW *= beta1; mW += (1 - beta1) * grad_W
            vW *= beta2; vW += (1 - beta2) * grad_W * grad_W
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)

            # Update b
            mb *= beta1; mb += (1 - beta1) * grad_b
            vb *= beta2; vb += (1 - beta2) * grad_b * grad_b
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

    # Evaluation
    if tune_idx is not None:
        eval_idx = tune_idx
    else:
        eval_idx = train_idx
    correct = 0
    for ex_idx in eval_idx:
        s_vec = E[buckets_list[ex_idx]].sum(axis=0)
        scores = s_vec @ W + b
        pred = scores.argmax()
        if pred == y[ex_idx]:
            correct += 1
    acc = correct / len(eval_idx)
    return acc, {"E": E, "W": W, "b": b}

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(X)

    rng = np.random.default_rng(SEED)

    # Precompute buckets for each example for each hyperparameter setting? max_n varies.
    # We'll compute on the fly inside train_eval for each hp (since max_n changes).
    # But we can precompute for each max_n value present in grid.
    max_n_vals = set(hp["max_n"] for hp in GRID)
    buckets_cache = {}
    for max_n in max_n_vals:
        buckets_cache[max_n] = [get_buckets(X[i], 0, max_n) for i in range(n)]  # B not needed yet

    # Tuning split: last 20%
    split = int(0.8 * n)
    tune_idx = np.arange(split, n)

    best_acc = -1
    best_hp = None
    best_model = None

    for hp in GRID:
        B = hp["B"]
        max_n = hp["max_n"]
        # Convert cached buckets (which used B=0) to actual buckets by taking modulo B
        buckets_list = [[bkt % B for bkt in buckets_cache[max_n][i]] for i in range(n)]
        acc, model = train_eval(X, y, buckets_list, C, hp, rng, tune_idx)
        print(f"hp {hp} -> tune acc {acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
            best_model = model

    print(f"Best hp: {best_hp} with acc {best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best hyperparameters
    B = best_hp["B"]
    max_n = best_hp["max_n"]
    buckets_list = [[bkt % B for bkt in buckets_cache[max_n][i]] for i in range(n)]
    _, final_model = train_eval(X, y, buckets_list, C, best_hp, rng, tune_idx=None)

    # Write weights.bin
    # Magic: 0x484E4731 ('HNG1' little-endian)
    # Header: magic, d, H=0, C, B, D, max_n (7 int32)
    # Then E (B*D float32), W (D*C float32), b (C float32)
    E, W, b = final_model["E"], final_model["W"], final_model["b"]
    header = struct.pack("<7i", 0x484E4731, d, 0, C, B, best_hp["D"], max_n)
    out = header + E.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-hashngram inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64). */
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

/* FNV-1a 64-bit hash, identical to Python implementation. */
static uint64_t fnv1a_64(const unsigned char *data, int len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x484E4731) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    uint32_t B = (uint32_t)hd[4];
    int D = hd[5], max_n = hd[6];
    if (d != 16 || H != 0 || C != 65 || D <= 0 || max_n <= 0 || max_n > 16) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    long expected = 28L + 4L * ((long)B * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 7);
    const float *W = E + (long)B * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)malloc(sizeof(float) * D);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Accumulate embeddings for all n-grams (length 1..max_n). */
        for (int j = 0; j < D; j++) acc[j] = 0.0f;
        for (int start = 0; start < d; start++) {
            for (int L = 1; L <= max_n; L++) {
                if (start + L > d) break;
                uint64_t h = fnv1a_64(xi + start, L);
                uint32_t bucket = h % B;
                const float *emb = E + (long)bucket * D;
                for (int j = 0; j < D; j++) acc[j] += emb[j];
            }
        }

        /* Linear layer: scores = acc @ W + b */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < D; j++) {
            float a = acc[j];
            if (a == 0.0f) continue;
            const float *w = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += a * w[c];
        }

        /* Argmax (first max wins). */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```