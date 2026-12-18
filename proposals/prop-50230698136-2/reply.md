```hypothesis
Family: label-tcn (Temporal CNN). A 1D CNN with 16 filters (kernel=5) + global average pooling + linear head captures local temporal disruptions (spikes, frequency shifts, level steps) that per-position linear models miss. The fixed quantization (x+4)/8*255 allows fixed input normalization. Expects >95% dev accuracy vs ~90% for label-linear. Fails if 4000 samples are too few for conv weights or anomalies are purely global.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 60
F, K, C = 16, 5, 2
D = 64
PAD = K // 2
OUT_LEN = D
MAGIC = 0x54434E31

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    return (x.astype(np.float32) - 127.5) / 127.5

def conv1d_forward(x, w, b):
    n, d, _ = x.shape
    out = np.zeros((n, OUT_LEN, F), np.float32)
    for f in range(F):
        for t in range(OUT_LEN):
            s = b[f]
            for k in range(K):
                idx = t + k - PAD
                if 0 <= idx < d:
                    s += x[:, idx, 0] * w[f, k]
            out[:, t, f] = s
    return out

def conv1d_backward(dy, x, w):
    n, d, _ = x.shape
    dw = np.zeros_like(w)
    db = np.zeros_like(b)
    dx = np.zeros_like(x)
    for f in range(F):
        db[f] = dy[:, :, f].sum()
        for k in range(K):
            for t in range(OUT_LEN):
                idx = t + k - PAD
                if 0 <= idx < d:
                    dw[f, k] += (dy[:, t, f] * x[:, idx, 0]).sum()
                    dx[:, idx, 0] += dy[:, t, f] * w[f, k]
    return dx, dw, db

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad, probs

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    n = X_bytes.shape[0]
    assert card["input"]["bytes"] == D and card["classes"] == C

    rng = np.random.default_rng(SEED)
    X = normalize(X_bytes)[:, :, None]

    split = int(0.8 * n)
    idx = rng.permutation(n)
    tr_idx, va_idx = idx[:split], idx[split:]

    w = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b = np.zeros(F, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [w, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    best_acc, best_params = 0, None
    for epoch in range(EPOCHS):
        rng.shuffle(tr_idx)
        for s in range(0, len(tr_idx), BATCH):
            batch_idx = tr_idx[s:s+BATCH]
            x, yy = X[batch_idx], y[batch_idx]

            h = conv1d_forward(x, w, b)
            h = np.maximum(h, 0)
            pool = h.mean(axis=1)
            logits = pool @ W2 + b2

            loss, grad, _ = softmax_cross_entropy(logits, yy)

            dpool = grad @ W2.T
            dh = dpool[:, None, :] / OUT_LEN
            dh *= (h > 0)
            dx, dw, db = conv1d_backward(dh, x, w)
            dW2 = pool.T @ grad + L2 * W2
            db2 = grad.sum(0)

            grads = [dw, db, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = 0.9 * m + 0.1 * gr
                v = 0.999 * v + 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[i] = (m, v)

        h = conv1d_forward(X[va_idx], w, b)
        h = np.maximum(h, 0)
        pool = h.mean(axis=1)
        logits = pool @ W2 + b2
        pred = logits.argmax(1)
        acc = (pred == y[va_idx]).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    w, b, W2, b2 = best_params
    out = struct.pack("<5i", MAGIC, D, F, K, C)
    out += w.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], F = hd[2], K = hd[3], C = hd[4];
    const int PAD = K / 2, OUT_LEN = D;
    long expected = 20L + 4L*(F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *w = (const float *)(hd + 5);
    const float *b = w + F*K;
    const float *W2 = b + F;
    const float *b2 = W2 + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * OUT_LEN * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        for (int f = 0; f < F; f++) {
            for (int t = 0; t < OUT_LEN; t++) {
                float sum = b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (0 <= idx && idx < D) {
                        float xv = (xi[idx] - 127.5f) / 127.5f;
                        sum += xv * w[f*K + kk];
                    }
                }
                h[t*F + f] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < OUT_LEN; t++) s += h[t*F + f];
            pool[f] = s / OUT_LEN;
        }

        for (int c = 0; c < C; c++) {
            float s = b2[c];
            for (int f = 0; f < F; f++) s += pool[f] * W2[f*C + c];
            logits[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```