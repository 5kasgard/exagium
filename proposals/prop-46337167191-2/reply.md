```hypothesis
Family: label-emb (embedding bag + ReLU + linear). Each of the 16 context positions has a 256×H embedding table; the 16 vectors are summed, passed through ReLU, then a linear layer to 65 classes. This captures position-wise interactions via the non-linearity while keeping inference at O(16·H + H·65). Tuning H, learning rate, and regularization on the last 20% of train should yield >0.34 dev accuracy (beating label-linear's 0.3375). If accuracy does not exceed label-linear, the task is essentially linear or H is too small.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    tune_size = n // 5
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    best_acc = -1.0
    best_params = None
    best_emb = best_W = best_b = None

    for H in (32, 64, 128):
        for lr in (0.01, 0.03, 0.1):
            for l2 in (1e-4, 1e-5):
                for batch in (64, 128):
                    for epochs in (5, 10, 20):
                        rng = np.random.default_rng(SEED)
                        emb = (rng.uniform(-1, 1, (d, 256, H)) * math.sqrt(6.0 / 256)).astype(np.float32)
                        W = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
                        b = np.zeros(C, np.float32)
                        m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
                        m_W, v_W = np.zeros_like(W), np.zeros_like(W)
                        m_b, v_b = np.zeros_like(b), np.zeros_like(b)
                        t = 0
                        n_tr = train_X.shape[0]
                        for _ in range(epochs):
                            order = rng.permutation(n_tr)
                            for s in range(0, n_tr, batch):
                                idx = order[s:s + batch]
                                Xb, yb = train_X[idx], train_y[idx]
                                h = np.zeros((len(yb), H), np.float32)
                                for j in range(d):
                                    h += emb[j, Xb[:, j]]
                                h_relu = np.maximum(h, 0)
                                logits = h_relu @ W + b
                                max_logits = logits.max(axis=1, keepdims=True)
                                exp_logits = np.exp(logits - max_logits)
                                probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                                probs[np.arange(len(yb)), yb] -= 1.0
                                probs /= len(yb)
                                grad_W = h_relu.T @ probs
                                grad_b = probs.sum(axis=0)
                                grad_h_relu = probs @ W.T
                                grad_h = grad_h_relu * (h > 0)
                                grad_emb = np.zeros_like(emb)
                                for j in range(d):
                                    np.add.at(grad_emb[j], Xb[:, j], grad_h)
                                grad_W += l2 * W
                                grad_b += l2 * b
                                grad_emb += l2 * emb
                                t += 1
                                beta1, beta2 = 0.9, 0.999
                                for param, grad, m, v in ((emb, grad_emb, m_emb, v_emb),
                                                          (W, grad_W, m_W, v_W),
                                                          (b, grad_b, m_b, v_b)):
                                    m *= beta1; m += (1 - beta1) * grad
                                    v *= beta2; v += (1 - beta2) * grad * grad
                                    m_hat = m / (1 - beta1 ** t)
                                    v_hat = v / (1 - beta2 ** t)
                                    param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                        h = np.zeros((tune_X.shape[0], H), np.float32)
                        for j in range(d):
                            h += emb[j, tune_X[:, j]]
                        h_relu = np.maximum(h, 0)
                        logits = h_relu @ W + b
                        acc = (logits.argmax(axis=1) == tune_y).mean()
                        if acc > best_acc:
                            best_acc = acc
                            best_params = (H, lr, l2, batch, epochs)
                            best_emb, best_W, best_b = emb.copy(), W.copy(), b.copy()

    print(f"Best tune acc: {best_acc:.4f} with {best_params}", file=sys.stderr)

    H, lr, l2, batch, epochs = best_params
    rng = np.random.default_rng(SEED)
    emb = (rng.uniform(-1, 1, (d, 256, H)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b = np.zeros(C, np.float32)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            h = np.zeros((len(yb), H), np.float32)
            for j in range(d):
                h += emb[j, Xb[:, j]]
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W + b
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            grad_W = h_relu.T @ probs
            grad_b = probs.sum(axis=0)
            grad_h_relu = probs @ W.T
            grad_h = grad_h_relu * (h > 0)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], Xb[:, j], grad_h)
            grad_W += l2 * W
            grad_b += l2 * b
            grad_emb += l2 * emb
            t += 1
            beta1, beta2 = 0.9, 0.999
            for param, grad, m, v in ((emb, grad_emb, m_emb, v_emb),
                                      (W, grad_W, m_W, v_W),
                                      (b, grad_b, m_b, v_b)):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x454D4231  # EMB1
    out = struct.pack("<4i", magic, d, H, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * H;
    const float *b = W + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < H; u++) h[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * H;
            for (int u = 0; u < H; u++) h[u] += e[u];
        }
        for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            const float *w = W + (long)u * C;
            for (int c = 0; c < C; c++) s[c] += hu * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```