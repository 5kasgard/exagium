```hypothesis
Family: label-diffmlp. Anomalies (spikes, level shifts, frequency changes) in sinusoidal windows manifest as large local derivatives. A small MLP on raw bytes plus first/second differences (189 features) captures these temporal patterns better than linear on raw bytes alone. If dev accuracy does not exceed label-linear by >1%, the feature set is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H = 16  # hidden units


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    raw = X.astype(np.float32)
    diff1 = raw[:, 1:] - raw[:, :-1]
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    return np.concatenate([raw, diff1, diff2], axis=1)  # (n, 189)


def softmax_grad(logits, yy):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(yy)), yy] -= 1.0
    return (probs / len(yy)).astype(np.float32)


def train_loop(feats, y, n, d, rng, epochs):
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(2, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X_bytes.shape[0]
    split = int(0.8 * n_total)

    # Tuning split
    feats_train = extract_features(X_bytes[:split])
    feats_tune = extract_features(X_bytes[split:])
    y_train, y_tune = y[:split], y[split:]

    mean = feats_train.mean(axis=0)
    std = feats_train.std(axis=0)
    std[std == 0] = 1.0
    feats_train_n = (feats_train - mean) / std
    feats_tune_n = (feats_tune - mean) / std

    rng = np.random.default_rng(SEED)
    params = train_loop(feats_train_n, y_train, split, 189, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / split)))

    # Evaluate on tune
    W1, b1, W2, b2 = params
    a_tune = feats_tune_n @ W1 + b1
    h_tune = np.maximum(a_tune, 0)
    logits_tune = h_tune @ W2 + b2
    preds = logits_tune.argmax(axis=1)
    tune_acc = (preds == y_tune).mean()
    print(f"Tune accuracy: {tune_acc:.4f}", file=sys.stderr)

    # Retrain on all data
    feats_all = extract_features(X_bytes)
    feats_all_n = (feats_all - mean) / std
    rng = np.random.default_rng(SEED)
    W1, b1, W2, b2 = train_loop(feats_all_n, y, n_total, 189, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / n_total)))

    # Save weights: magic, d, H, C; mean[d], std[d], W1[d*H], b1[H], W2[H*C], b2[C]
    magic = 0x44494646  # "DIFF"
    out = struct.pack("<4i", magic, 189, H, 2)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 189 || C != 2 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * (d * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *mean = (float *)(wbuf + 16);
    float *std = mean + d;
    float *W1 = std + d;
    float *b1 = W1 + (long)d * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *feats = malloc(d * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int j = 0; j < 64; j++) feats[j] = (float)xi[j];
        for (int j = 0; j < 63; j++) feats[64 + j] = (float)xi[j + 1] - (float)xi[j];
        for (int j = 0; j < 62; j++) feats[64 + 63 + j] = feats[64 + j + 1] - feats[64 + j];

        for (int j = 0; j < d; j++) {
            float s = std[j];
            feats[j] = (feats[j] - mean[j]) / (s != 0.0f ? s : 1.0f);
        }

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d; j++) sum += feats[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(feats); free(hidden); free(scores);
    return 0;
}
```