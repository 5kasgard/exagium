```hypothesis
Family: label-emb (embedding-based feedforward network). Each of the 16 context positions has a learned 256×D embedding; concatenated embeddings feed a linear classifier (optionally with one ReLU layer). This captures positional n-gram statistics with parameter sharing across positions, outperforming bag-of-bytes models. Fails if D and H are too small to model the 65-class distribution or if training data is insufficient for dense embeddings.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 12345

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, C, D, H, rng):
    params = {}
    params["E"] = [rng.uniform(-0.1, 0.1, (256, D)).astype(np.float32) for _ in range(d)]
    if H:
        params["W1"] = rng.uniform(-0.1, 0.1, (d * D, H)).astype(np.float32)
        params["b1"] = np.zeros(H, np.float32)
        params["W2"] = rng.uniform(-0.1, 0.1, (H, C)).astype(np.float32)
        params["b2"] = np.zeros(C, np.float32)
    else:
        params["W"] = rng.uniform(-0.1, 0.1, (d * D, C)).astype(np.float32)
        params["b"] = np.zeros(C, np.float32)
    return params

def forward(X, params, d, D, H):
    n = X.shape[0]
    emb = np.empty((n, d * D), np.float32)
    for j in range(d):
        emb[:, j * D:(j + 1) * D] = params["E"][j][X[:, j]]
    if H:
        h = np.maximum(0, emb @ params["W1"] + params["b1"])
        return h @ params["W2"] + params["b2"], emb, h
    else:
        return emb @ params["W"] + params["b"], emb, None

def loss_grad(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def backward(X, emb, h, grad_out, params, d, D, H, L2):
    n = X.shape[0]
    grads = {}
    if H:
        grads["W2"] = h.T @ grad_out + L2 * params["W2"]
        grads["b2"] = grad_out.sum(0)
        gh = grad_out @ params["W2"].T
        gh *= (h > 0)
        grads["W1"] = emb.T @ gh + L2 * params["W1"]
        grads["b1"] = gh.sum(0)
        gemb = gh @ params["W1"].T
    else:
        grads["W"] = emb.T @ grad_out + L2 * params["W"]
        grads["b"] = grad_out.sum(0)
        gemb = grad_out @ params["W"].T
    grads["E"] = [np.zeros_like(params["E"][j]) for j in range(d)]
    for j in range(d):
        np.add.at(grads["E"][j], X[:, j], gemb[:, j * D:(j + 1) * D])
        grads["E"][j] += L2 * params["E"][j]
    return grads

def adam_step(params, grads, state, t, lr):
    for key in params:
        if key == "E":
            for j in range(len(params[key])):
                m, v = state[key][j]
                g = grads[key][j]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[key][j] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        else:
            m, v = state[key]
            g = grads[key]
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            params[key] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def train_model(X, y, val_X, val_y, d, C, cfg, init_params=None):
    rng = np.random.default_rng(SEED)
    D, H = cfg["D"], cfg["H"]
    if init_params is None:
        params = init_params(d, C, D, H, rng)
    else:
        params = init_params
    state = {}
    for key in params:
        if key == "E":
            state[key] = [(np.zeros_like(p), np.zeros_like(p)) for p in params[key]]
        else:
            state[key] = (np.zeros_like(params[key]), np.zeros_like(params[key]))
    n = X.shape[0]
    batch = cfg["BATCH"]
    epochs = cfg["EPOCHS"]
    lr = cfg["LR"]
    L2 = cfg["L2"]
    t = 0
    best_val = -1
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            logits, emb, h = forward(xb, params, d, D, H)
            grad_out = loss_grad(logits, yb)
            grads = backward(xb, emb, h, grad_out, params, d, D, H, L2)
            t += 1
            adam_step(params, grads, state, t, lr)
        if val_X is not None:
            val_logits, _, _ = forward(val_X, params, d, D, H)
            val_pred = val_logits.argmax(1)
            val_acc = (val_pred == val_y).mean()
            if val_acc > best_val:
                best_val = val_acc
                best_params = {k: (v.copy() if k != "E" else [e.copy() for e in v]) for k, v in params.items()}
    if best_params is not None:
        return best_params
    return params

def evaluate(X, y, params, d, C, cfg):
    logits, _, _ = forward(X, params, d, cfg["D"], cfg["H"])
    return (logits.argmax(1) == y).mean()

def write_weights(path, params, d, C, cfg):
    D, H = cfg["D"], cfg["H"]
    magic = 0x454D424C  # 'L','B','M','E' in little-endian
    header = struct.pack("<5i", magic, d, H, C, D)
    chunks = [header]
    for j in range(d):
        chunks.append(params["E"][j].astype("<f4").tobytes())
    if H:
        chunks.append(params["W1"].astype("<f4").tobytes())
        chunks.append(params["b1"].astype("<f4").tobytes())
        chunks.append(params["W2"].astype("<f4").tobytes())
        chunks.append(params["b2"].astype("<f4").tobytes())
    else:
        chunks.append(params["W"].astype("<f4").tobytes())
        chunks.append(params["b"].astype("<f4").tobytes())
    open(path, "wb").write(b"".join(chunks))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    tune_size = n // 5
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    configs = [
        {"D": 32, "H": 64, "LR": 3e-3, "L2": 1e-4, "BATCH": 64, "EPOCHS": 50},
        {"D": 64, "H": 0, "LR": 3e-3, "L2": 1e-4, "BATCH": 64, "EPOCHS": 50},
        {"D": 32, "H": 0, "LR": 3e-3, "L2": 1e-4, "BATCH": 64, "EPOCHS": 50},
        {"D": 64, "H": 64, "LR": 1e-3, "L2": 1e-4, "BATCH": 128, "EPOCHS": 30},
    ]

    best_acc = -1
    best_cfg = None
    best_params = None
    for cfg in configs:
        params = train_model(train_X, train_y, tune_X, tune_y, d, C, cfg)
        acc = evaluate(tune_X, tune_y, params, d, C, cfg)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params

    final_params = train_model(X, y, None, None, d, C, best_cfg, init_params=best_params)
    write_weights(sys.argv[4], final_params, d, C, best_cfg)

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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], D = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 20;
    expected += 4L * d * 256 * D;
    if (H) {
        expected += 4L * (d * D * H + H + H * C + C);
    } else {
        expected += 4L * (d * D * C + C);
    }
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + (long)d * 256 * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    const float *W = W1;
    const float *b = b1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * D);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            const float *src = E + ((long)j * 256 + xi[j]) * D;
            memcpy(emb + (long)j * D, src, D * sizeof(float));
        }
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int w = 0; w < d * D; w++) sum += emb[w] * W1[(long)w * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b[c];
                for (int w = 0; w < d * D; w++) sum += emb[w] * W[(long)w * C + c];
                scores[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```