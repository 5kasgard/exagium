```hypothesis
Family: label-embmlp (embedding + one ReLU hidden layer). 
Why: The 16-byte context has strong positional patterns; per-position byte embeddings capture this better than one-hot linear while staying small. A hidden layer adds non-linearity for character-level dynamics. 
Failure signal: dev accuracy ≤ 0.3375 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-embmlp: per-position byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
CONFIGS = [
    # E, H, lr, batch, epochs
    (16, 32, 1e-3, 128, 15),
    (32, 64, 1e-3, 128, 12),
    (16, 64, 1e-3, 128, 12),
    (32, 32, 1e-3, 128, 15),
    (8, 32, 1e-3, 128, 20),   # linear-like capacity
]

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X, y, d, C, E, H, lr, batch, epochs, rng):
    n = X.shape[0]
    # init
    scale_emb = math.sqrt(3.0 / E)
    emb = rng.uniform(-scale_emb, scale_emb, (d, 256, E)).astype(np.float32)
    if H:
        W1 = rng.uniform(-math.sqrt(6.0/E), math.sqrt(6.0/E), (E, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.uniform(-math.sqrt(6.0/H), math.sqrt(6.0/H), (H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        Wout = rng.uniform(-math.sqrt(6.0/E), math.sqrt(6.0/E), (E, C)).astype(np.float32)
        bout = np.zeros(C, np.float32)
        params = [emb, Wout, bout]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            # forward
            emb_sum = np.zeros((len(yb), E), np.float32)
            for j in range(d):
                emb_sum += emb[j, xb[:, j]]
            if H:
                h = np.maximum(emb_sum @ W1 + b1, 0)
                logits = h @ W2 + b2
            else:
                logits = emb_sum @ Wout + bout
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # backward
            if H:
                grad_W2 = h.T @ probs
                grad_b2 = probs.sum(axis=0)
                grad_h = probs @ W2.T
                grad_h[h <= 0] = 0.0
                grad_W1 = emb_sum.T @ grad_h
                grad_b1 = grad_h.sum(axis=0)
                grad_emb_sum = grad_h @ W1.T
            else:
                grad_Wout = emb_sum.T @ probs
                grad_bout = probs.sum(axis=0)
                grad_emb_sum = probs @ Wout.T
            # accumulate embedding grads
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # grad_emb_sum[:, k] corresponds to emb[j, xb[:, j], k]
                for k in range(E):
                    np.add.at(grad_emb[j, :, k], xb[:, j], grad_emb_sum[:, k])
            # adam update
            t += 1
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2] if H else [grad_emb, grad_Wout, grad_bout]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def eval_model(X, y, d, C, E, H, params):
    n = X.shape[0]
    emb = params[0]
    if H:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
    else:
        Wout, bout = params[1], params[2]
    # process in chunks to avoid memory blow
    chunk = 4096
    correct = 0
    for i in range(0, n, chunk):
        xb = X[i:i+chunk]
        yb = y[i:i+chunk]
        emb_sum = np.zeros((len(yb), E), np.float32)
        for j in range(d):
            emb_sum += emb[j, xb[:, j]]
        if H:
            h = np.maximum(emb_sum @ W1 + b1, 0)
            logits = h @ W2 + b2
        else:
            logits = emb_sum @ Wout + bout
        correct += (logits.argmax(axis=1) == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_cfg = -1, None, None
    for cfg in CONFIGS:
        E, H, lr, batch, epochs = cfg
        rng_cfg = np.random.default_rng(SEED)  # same init per config
        params = train_model(X_train, y_train, d, C, E, H, lr, batch, epochs, rng_cfg)
        acc = eval_model(X_val, y_val, d, C, E, H, params)
        print(f"cfg {cfg} val_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc, best_params, best_cfg = acc, params, cfg
    print(f"best cfg {best_cfg} val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on full data with best config
    E, H, lr, batch, epochs = best_cfg
    rng_final = np.random.default_rng(SEED)
    final_params = train_model(X, y, d, C, E, H, lr, batch, epochs, rng_final)

    # write weights: magic, d, E, H, C, then embeddings[d][256][E], then hidden/output
    magic = 0x454D424D  # 'EMBM'
    emb = final_params[0]
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    if H:
        W1, b1, W2, b2 = final_params[1], final_params[2], final_params[3], final_params[4]
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        Wout, bout = final_params[1], final_params[2]
        out += Wout.astype("<f4").tobytes()
        out += bout.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic(0x454D424D), d, E, H, C (int32 each),
 *   embeddings[d][256][E] (float32),
 *   if H>0: W1[E][H], b1[H], W2[H][C], b2[C]
 *   else:   Wout[E][C], bout[C] */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0 || C <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20;
    expected += (long)d * 256 * E * 4;
    if (H) {
        expected += (long)E * H * 4 + H * 4 + (long)H * C * 4 + C * 4;
    } else {
        expected += (long)E * C * 4 + C * 4;
    }
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    const float *Wout = W1; /* reuse when H=0 */
    const float *bout = b1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(emb_sum, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int k = 0; k < E; k++) emb_sum[k] += e[k];
        }
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int k = 0; k < E; k++) sum += emb_sum[k] * W1[(long)k * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = bout[c];
                for (int k = 0; k < E; k++) sum += emb_sum[k] * Wout[(long)k * C + c];
                logits[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```