```hypothesis
Propose label-binned: discretize each 0..16 pixel into a few equal-frequency bins, one-hot encode, and train a linear model (logistic regression) with Adam. This adds non-linear decision boundaries while keeping inference a simple table lookup per pixel (O(d*B*C) flops). Expect dev accuracy >0.965 (beats label-linear 0.9613) with Ir/item near label-linear (~5000). If dev accuracy ≤0.965, the binning does not help enough.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
# Candidate bin counts to try on tuning split
BIN_CANDIDATES = [2, 4, 8, 16]
MAGIC = 0x42494E31  # "BIN1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(thresholds, B):
    """thresholds: uint8 array of length B-1, sorted. Returns (256, B) float32 one-hot."""
    E = np.zeros((256, B), dtype=np.float32)
    for v in range(256):
        # bin index = number of thresholds <= v
        b = np.searchsorted(thresholds, v, side='right')
        E[v, b] = 1.0
    return E


def train_linear(Z, y, C, rng):
    """Train linear model (no hidden layer) with Adam. Returns W (k,C), b (C)."""
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def evaluate(Z, y, W, b):
    S = Z @ W + b
    pred = S.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Split: last 20% for tuning (file order)
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    best_B = BIN_CANDIDATES[0]
    best_acc = -1.0
    best_thresholds = None
    best_encodings = None

    for B in BIN_CANDIDATES:
        # Compute thresholds per feature on training portion
        thresholds_list = []
        for j in range(d):
            vals = X_train[:, j].astype(np.float64)
            # Use quantiles to get B-1 thresholds
            if B == 1:
                thresholds = np.array([], dtype=np.uint8)
            else:
                qs = np.linspace(0, 100, B + 1)[1:-1]
                # numpy percentile with linear interpolation, then round to nearest uint8
                th = np.percentile(vals, qs, method='inverted_cdf')
                th = np.clip(np.round(th), 0, 255).astype(np.uint8)
                # Ensure strictly increasing
                for i in range(1, len(th)):
                    if th[i] <= th[i-1]:
                        th[i] = th[i-1] + 1
                thresholds = th
            thresholds_list.append(thresholds)

        # Build encodings
        encodings = [build_encoding(th, B) for th in thresholds_list]

        # Build Z for train and tune
        def make_Z(Xsub):
            return np.concatenate([encodings[j][Xsub[:, j]] for j in range(d)], axis=1).astype(np.float32)

        Z_train = make_Z(X_train)
        Z_tune = make_Z(X_tune)

        # Train
        W, b = train_linear(Z_train, y_train, C, rng)

        # Evaluate
        acc = evaluate(Z_tune, y_tune, W, b)
        if acc > best_acc:
            best_acc = acc
            best_B = B
            best_thresholds = thresholds_list
            best_encodings = encodings

    # Retrain on full data with best_B
    Z_full = np.concatenate([best_encodings[j][X[:, j]] for j in range(d)], axis=1).astype(np.float32)
    W, b = train_linear(Z_full, y, C, rng)

    # Prepare weights file
    # Magic, d, B, C
    header = struct.pack("<4i", MAGIC, d, best_B, C)
    # Thresholds: for each feature, B-1 uint8
    thresholds_bytes = b"".join(th.tobytes() for th in best_thresholds)
    # Weights: d * B * C float32 (feature-major, then bin, then class)
    # Our W is (d*B, C). Need to reshape to (d, B, C) and flatten in that order.
    W_reshaped = W.reshape(d, best_B, C).astype("<f4")
    weights_bytes = W_reshaped.tobytes()
    # Bias
    bias_bytes = b.astype("<f4").tobytes()

    out = header + thresholds_bytes + weights_bytes + bias_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Binned linear model for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index.
 * Weights format: magic(0x42494E31), d, B, C (int32 each);
 *   thresholds: d*(B-1) uint8;
 *   weights: d*B*C float32 (feature-major, then bin, then class);
 *   bias: C float32. */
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
    if (nw < 16 || hd[0] != 0x42494E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], B = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || B < 1) { fprintf(stderr, "bad header\n"); return 3; }

    // Expected weight file size
    long expected = 16L
                  + (long)d * (B - 1)               // thresholds (uint8)
                  + (long)d * B * C * 4             // weights (float32)
                  + (long)C * 4;                    // bias (float32)
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const unsigned char *th = (const unsigned char *)(hd + 4);
    const float *W = (const float *)(th + (long)d * (B - 1));
    const float *bias = W + (long)d * B * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    if (!scores) { fprintf(stderr, "oom\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize scores with bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // For each feature
        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            const unsigned char *th_j = th + (long)j * (B - 1);
            // Find bin (linear search, B is small)
            int bin = 0;
            while (bin < B - 1 && val > th_j[bin]) bin++;
            // Add weights for this bin
            const float *w_bin = W + ((long)j * B + bin) * C;
            for (int c = 0; c < C; c++) scores[c] += w_bin[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```