```hypothesis
Family: label-srn (Simple Recurrent Network). A small Elman RNN with learned embeddings processes the 16-byte context sequentially, capturing sequential dependencies that n-gram and bag-of-words models miss. It should exceed label-kn's 0.5157 dev accuracy because RNNs naturally model variable-length context and have proven strong on character-level language modeling. If dev accuracy stays ≤0.50, the hypothesis fails.
```
```python
"""label-srn: Simple Recurrent Network for next-character prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
EPOCHS_TUNE = 5
EPOCHS_FULL = 20
LR_GRID = [1e-3, 3e-3]
E_GRID = [16, 32, 64]
H_GRID = [32, 64, 128]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, C):
    emb, W_xh, W_hh, b_h, W_hy, b_y = params
    H = b_h.shape[0]
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        xb = X[s:s+1024]
        yb = y[s:s+1024]
        h = np.zeros((len(xb), H), np.float32)
        for step in range(16):
            h = np.tanh(emb[xb[:, step]] @ W_xh + h @ W_hh + b_h)
        logits = h @ W_hy + b_y
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def train_split(X_tr, y_tr, X_val, y_val, E, H, lr, epochs, rng):
    C = 65
    # init
    emb = (rng.uniform(-1, 1, (C, E)) * math.sqrt(6.0 / C)).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_y = np.zeros(C, np.float32)
    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    n = X_tr.shape[0]
    best_val = 0.0
    best_params = None
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bs = len(idx)
            # forward
            h = np.zeros((bs, H), np.float32)
            h_states = np.zeros((16, bs, H), np.float32)
            emb_batch = emb[xb]  # (bs, 16, E)
            for step in range(16):
                h = np.tanh(emb_batch[:, step] @ W_xh + h @ W_hh + b_h)
                h_states[step] = h
            logits = h @ W_hy + b_y
            # softmax + loss gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(bs), yb] -= 1.0
            dlogits /= bs
            # output gradients
            dW_hy = h.T @ dlogits
            db_y = dlogits.sum(axis=0)
            dh = dlogits @ W_hy.T
            # bptt
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            demb = np.zeros_like(emb)
            for step in reversed(range(16)):
                dtanh = dh * (1 - h_states[step]**2)
                db_h += dtanh.sum(axis=0)
                dW_xh += emb_batch[:, step].T @ dtanh
                prev_h = h_states[step-1] if step > 0 else np.zeros((bs, H), np.float32)
                dW_hh += prev_h.T @ dtanh
                demb[xb[:, step]] += dtanh @ W_xh.T
                dh = dtanh @ W_hh.T
            grads = [demb, dW_xh, dW_hh, db_h, dW_hy, db_y]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        val_acc = accuracy(params, X_val, y_val, C)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16 and C == 65
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_overall = (0.0, None, None, None, None)
    for E in E_GRID:
        for H in H_GRID:
            for lr in LR_GRID:
                params, val_acc = train_split(X_tr, y_tr, X_val, y_val, E, H, lr, EPOCHS_TUNE, rng)
                if val_acc > best_overall[0]:
                    best_overall = (val_acc, params, E, H, lr)
                    print(f"tune: E={E} H={H} lr={lr} val_acc={val_acc:.4f}", file=sys.stderr)

    _, params, E, H, lr = best_overall
    print(f"best: E={E} H={H} lr={lr} val_acc={best_overall[0]:.4f}", file=sys.stderr)
    # retrain on full data
    full_params, _ = train_split(X, y, X_val, y_val, E, H, lr, EPOCHS_FULL, rng)
    emb, W_xh, W_hh, b_h, W_hy, b_y = full_params

    # write weights
    magic = 0x53524E31  # 'SRN1'
    header = struct.pack("<5I", magic, d, E, H, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-srn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x53524E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (65L * E + E * H + H * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_xh = emb + 65L * E;
    const float *W_hh = W_xh + (long)E * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float)); // for W_xh^T * dtanh etc. not needed in inference

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // init hidden state
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            unsigned char c = xi[step];
            const float *e = emb + (long)c * E;
            // compute h_new = tanh(e @ W_xh + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W_xh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[k2 * H + j];
                h[j] = tanhf(sum);
            }
        }
        // output logits
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(logits);
    return 0;
}
```