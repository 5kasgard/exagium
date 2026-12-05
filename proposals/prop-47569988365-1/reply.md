```hypothesis
Family: label-rnn, a small Elman RNN with shared byte embeddings (256→H), tanh recurrence, and a linear output layer (H→65). Because the task is character-level language modeling with 16-byte context, an RNN can capture sequential dependencies that per-position lookup tables (label-linear) or n-grams (label-kn) miss, especially longer-range patterns. Training uses Adam on full 16-step BPTT with hyperparameters chosen on the tuning split. If dev accuracy does not exceed label-kn (0.5157) or inference cost exceeds label-kn significantly, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
H_CHOICES = [32, 64, 128]
LR = 1e-3
BATCH = 64
EPOCHS_TUNE = 3
EPOCHS_FULL = 10
L2 = 1e-5


def load_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(load_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in load_records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(n * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    def train_eval(H, X_tr, y_tr, X_va, y_va, epochs):
        scale = math.sqrt(6.0 / (256 + H))
        emb = rng.uniform(-scale, scale, (256, H)).astype(np.float32)
        W_hh = rng.uniform(-scale, scale, (H, H)).astype(np.float32)
        W_hy = rng.uniform(-scale, scale, (H, C)).astype(np.float32)
        b_h = np.zeros(H, np.float32)
        b_y = np.zeros(C, np.float32)
        params = [emb, W_hh, W_hy, b_h, b_y]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        n_tr = X_tr.shape[0]
        for _ in range(epochs):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s + BATCH]
                xb = X_tr[idx]
                yb = y_tr[idx]
                B = xb.shape[0]
                h = np.zeros((B, d + 1, H), dtype=np.float32)
                for step in range(d):
                    e = emb[xb[:, step]]
                    h[:, step + 1] = np.tanh(e + h[:, step] @ W_hh + b_h)
                logits = h[:, d] @ W_hy + b_y
                logits -= logits.max(axis=1, keepdims=True)
                exp_logits = np.exp(logits)
                probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                dlogits = probs
                dlogits[np.arange(B), yb] -= 1.0
                dlogits /= B
                dW_hy = h[:, d].T @ dlogits
                db_y = dlogits.sum(axis=0)
                dh_next = dlogits @ W_hy.T
                dW_hh = np.zeros_like(W_hh)
                db_h = np.zeros_like(b_h)
                demb = np.zeros_like(emb)
                for step in reversed(range(d)):
                    dh = dh_next * (1 - h[:, step + 1] ** 2)
                    db_h += dh.sum(axis=0)
                    dW_hh += h[:, step].T @ dh
                    np.add.at(demb, xb[:, step], dh)
                    dh_next = dh @ W_hh.T
                grads = [demb, dW_hh, dW_hy, db_h, db_y]
                t += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    g = g + L2 * p
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    m_hat = m[i] / (1 - 0.9 ** t)
                    v_hat = v[i] / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        B = X_va.shape[0]
        h = np.zeros((B, d + 1, H), dtype=np.float32)
        for step in range(d):
            e = emb[X_va[:, step]]
            h[:, step + 1] = np.tanh(e + h[:, step] @ W_hh + b_h)
        logits = h[:, d] @ W_hy + b_y
        preds = logits.argmax(axis=1)
        acc = (preds == y_va).mean()
        return acc, params

    best_H = H_CHOICES[0]
    best_acc = -1.0
    for H in H_CHOICES:
        acc, _ = train_eval(H, X_train, y_train, X_tune, y_tune, EPOCHS_TUNE)
        if acc > best_acc:
            best_acc = acc
            best_H = H
    _, final_params = train_eval(best_H, X, y, X_tune, y_tune, EPOCHS_FULL)
    emb, W_hh, W_hy, b_h, b_y = final_params
    magic = 0x524E4E4C  # 'LNNR'
    out = struct.pack("<4i", magic, d, best_H, C)
    out += emb.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x524E4E4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16L + 4L * (256L * H + (long)H * H + (long)H * C + H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *emb = p; p += 256 * H;
    const float *W_hh = p; p += H * H;
    const float *W_hy = p; p += H * C;
    const float *b_h = p; p += H;
    const float *b_y = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)calloc(H, sizeof(float));
    float *h_new = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * H;
            for (int j = 0; j < H; j++) {
                float sum = e[j] + b_h[j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[j * H + k];
                h_new[j] = tanhf(sum);
            }
            float *tmp = h; h = h_new; h_new = tmp;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```