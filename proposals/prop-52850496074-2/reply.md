```hypothesis
Family: haar-mlp. Haar wavelet transform + absolute value + 1-hidden-layer MLP.
Why: Anomalies (spikes, level shifts, frequency changes) create large-magnitude
wavelet coefficients at specific scales. The orthogonal Haar transform decorrelates
the sinusoidal background, absolute value provides non-linear magnitude detection,
and a small MLP learns scale-specific anomaly signatures. This differs from CNNs
(fixed non-linear filter bank vs learned), diff-linear (multi-scale + non-linearity
vs single-scale linear), and anofeat (learned vs hand-crafted features).
Failure: If dev accuracy <= 0.9815 (anofeat best) or instructions/item > 51793.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 42
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CHOICES = [8, 16, 32, 64]
INV_SQRT2 = 1.0 / math.sqrt(2.0)
MAGIC = 0x48414152  # "HAAR" as LE int32


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def haar_transform(x):
    n = len(x)
    step = 1
    while step < n:
        for i in range(0, n, 2 * step):
            for j in range(step):
                a = x[i + j]
                b = x[i + j + step]
                x[i + j] = (a + b) * INV_SQRT2
                x[i + j + step] = (a - b) * INV_SQRT2
        step *= 2


def preprocess(X_bytes, mean, std):
    X = (X_bytes.astype(np.float32) - mean) / std
    for i in range(X.shape[0]):
        haar_transform(X[i])
        np.abs(X[i], out=X[i])
    return X


def train_mlp(X, y, H, rng, n_epochs):
    n, d = X.shape
    C = 2
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_out = (probs / len(yy)).astype(np.float32)
            grad_h_relu = grad_out @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grads = [
                z.T @ grad_h + L2 * W1,
                grad_h.sum(0),
                h_relu.T @ grad_out + L2 * W2,
                grad_out.sum(0),
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(X, y, params):
    W1, b1, W2, b2 = params
    h = np.maximum(X @ W1 + b1, 0)
    logits = h @ W2 + b2
    return (logits.argmax(axis=1) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    X_train_bytes = X_bytes[train_idx]
    y_train = y[train_idx]
    X_val_bytes = X_bytes[val_idx]
    y_val = y[val_idx]

    mean = float(X_train_bytes.mean())
    std = float(X_train_bytes.std() or 1.0)

    X_train = preprocess(X_train_bytes.copy(), mean, std)
    X_val = preprocess(X_val_bytes.copy(), mean, std)

    rng = np.random.default_rng(SEED)
    best_H, best_acc, best_params = 16, -1.0, None
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))

    for H in H_CHOICES:
        params = train_mlp(X_train, y_train, H, rng, n_epochs)
        acc = evaluate(X_val, y_val, params)
        if acc > best_acc:
            best_acc, best_H, best_params = acc, H, params

    X_all = preprocess(X_bytes.copy(), mean, std)
    rng = np.random.default_rng(SEED)
    final_params = train_mlp(X_all, y, best_H, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / n)))
    W1, b1, W2, b2 = final_params

    out = struct.pack("<4i", MAGIC, d, best_H, 2)
    out += struct.pack("<ff", mean, std)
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void haar_transform(float *x) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (int step = 1; step < 64; step *= 2) {
        for (int i = 0; i < 64; i += 2 * step) {
            for (int j = 0; j < step; j++) {
                float a = x[i + j];
                float b = x[i + j + step];
                x[i + j] = (a + b) * inv_sqrt2;
                x[i + j + step] = (a - b) * inv_sqrt2;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x48414152) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || C != 2 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float mean = ptr[0], std = ptr[1];
    ptr += 2;

    float *W1 = ptr; ptr += (long)d * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += (long)H * C;
    float *b2 = ptr; ptr += C;

    long expected = 24 + 4L * ((long)d * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float buf[64], hidden[256], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int j = 0; j < 64; j++) buf[j] = (xi[j] - mean) / std;
        haar_transform(buf);
        for (int j = 0; j < 64; j++) if (buf[j] < 0) buf[j] = -buf[j];

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < 64; j++) sum += buf[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```