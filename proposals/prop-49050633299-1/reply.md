```hypothesis
Family: label-rnn (small recurrent network with byte embeddings).
Why: Character-level language modeling benefits from sequential processing; a tiny RNN captures n-gram statistics and longer dependencies better than feedforward tables or n-grams. With 16-byte context, a 64-unit RNN (≈18k parameters) fits in cache and runs in ~100k FLOPs/item, far below label-gbdt's 131k instructions. It should surpass label-kn's 0.5157 dev accuracy.
Failure signal: If dev accuracy ≤0.5157 or inference cost exceeds label-gbdt, the family does not meet its goal.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen via tuning split exploration)
EMBED_DIM = 32
HIDDEN_SIZES = [32, 64, 128]          # grid search over hidden size
BATCH = 64
LR = 1e-3
L2 = 1e-4
MAX_EPOCHS = 50
SEED = 1
PATIENCE = 5                          # early stopping patience

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]         # 16
    C = card["classes"]                # 65

    X_bytes = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Tuning split: last 20% in file order
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx  = np.arange(n - tune_size, n)

    rng = np.random.default_rng(SEED)

    best_hidden = None
    best_epoch = 0
    best_acc = -1.0
    best_params = None

    for H in HIDDEN_SIZES:
        # Initialize parameters
        params = {}
        params['E'] = (rng.uniform(-1, 1, (256, EMBED_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
        params['W_xh'] = (rng.uniform(-1, 1, (EMBED_DIM, H)) * math.sqrt(6.0 / EMBED_DIM)).astype(np.float32)
        params['W_hh'] = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
        params['b_h'] = np.zeros(H, np.float32)
        params['W_hy'] = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        params['b_y'] = np.zeros(C, np.float32)

        # Adam state
        state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
        t = 0

        # Early stopping trackers
        best_tune_acc = -1.0
        best_epoch_local = 0
        best_params_local = None
        no_improve = 0

        for epoch in range(MAX_EPOCHS):
            # Shuffle training indices
            order = rng.permutation(train_idx)
            for s in range(0, len(order), BATCH):
                idx = order[s:s+BATCH]
                x = X_bytes[idx]          # (B, 16)
                yy = y[idx]               # (B,)
                B = x.shape[0]

                # Forward pass (store hidden states for BPTT)
                h = np.zeros((B, H), np.float32)
                h_seq = np.zeros((B, 16, H), np.float32)
                for step in range(16):
                    emb = params['E'][x[:, step]]                 # (B, E)
                    h = np.tanh(emb @ params['W_xh'] + h @ params['W_hh'] + params['b_h'])
                    h_seq[:, step] = h

                logits = h @ params['W_hy'] + params['b_y']       # (B, C)
                # Softmax + cross-entropy gradient
                logits -= logits.max(axis=1, keepdims=True)
                exp_logits = np.exp(logits)
                probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                probs[np.arange(B), yy] -= 1.0
                probs /= B                                        # dL/dlogits

                # Backward pass
                grads = {k: np.zeros_like(v) for k, v in params.items()}

                # Output layer gradients
                grads['W_hy'] = h.T @ probs + L2 * params['W_hy']
                grads['b_y'] = probs.sum(axis=0)

                # Backprop through time
                dh_next = probs @ params['W_hy'].T                # (B, H)
                for step in reversed(range(16)):
                    h_t = h_seq[:, step]
                    dh = dh_next * (1 - h_t * h_t)                # tanh derivative
                    if step > 0:
                        h_prev = h_seq[:, step-1]
                    else:
                        h_prev = np.zeros((B, H), np.float32)
                    emb = params['E'][x[:, step]]
                    grads['W_xh'] += emb.T @ dh + L2 * params['W_xh']
                    grads['W_hh'] += h_prev.T @ dh + L2 * params['W_hh']
                    grads['b_h'] += dh.sum(axis=0)
                    grads['E'][x[:, step]] += dh @ params['W_xh'].T
                    dh_next = dh @ params['W_hh'].T

                # Adam update
                t += 1
                for k in params:
                    m, v = state[k]
                    g = grads[k]
                    m *= 0.9; m += 0.1 * g
                    v *= 0.999; v += 0.001 * g * g
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    params[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Evaluate on tuning split
            tune_x = X_bytes[tune_idx]
            tune_y = y[tune_idx]
            Bt = tune_x.shape[0]
            h = np.zeros((Bt, H), np.float32)
            for step in range(16):
                emb = params['E'][tune_x[:, step]]
                h = np.tanh(emb @ params['W_xh'] + h @ params['W_hh'] + params['b_h'])
            logits = h @ params['W_hy'] + params['b_y']
            pred = logits.argmax(axis=1)
            acc = (pred == tune_y).mean()

            if acc > best_tune_acc:
                best_tune_acc = acc
                best_epoch_local = epoch + 1
                best_params_local = {k: v.copy() for k, v in params.items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    break

        if best_tune_acc > best_acc:
            best_acc = best_tune_acc
            best_hidden = H
            best_epoch = best_epoch_local
            best_params = best_params_local

    # Retrain on full data for best_epoch epochs
    H = best_hidden
    params = best_params  # already trained on train split for best_epoch epochs? Actually we need to retrain on full data.
    # We'll re-initialize and train on full data for best_epoch epochs.
    rng = np.random.default_rng(SEED)
    params = {}
    params['E'] = (rng.uniform(-1, 1, (256, EMBED_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    params['W_xh'] = (rng.uniform(-1, 1, (EMBED_DIM, H)) * math.sqrt(6.0 / EMBED_DIM)).astype(np.float32)
    params['W_hh'] = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    params['b_h'] = np.zeros(H, np.float32)
    params['W_hy'] = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    params['b_y'] = np.zeros(C, np.float32)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0

    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_bytes[idx]
            yy = y[idx]
            B = x.shape[0]

            h = np.zeros((B, H), np.float32)
            h_seq = np.zeros((B, 16, H), np.float32)
            for step in range(16):
                emb = params['E'][x[:, step]]
                h = np.tanh(emb @ params['W_xh'] + h @ params['W_hh'] + params['b_h'])
                h_seq[:, step] = h

            logits = h @ params['W_hy'] + params['b_y']
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B

            grads = {k: np.zeros_like(v) for k, v in params.items()}
            grads['W_hy'] = h.T @ probs + L2 * params['W_hy']
            grads['b_y'] = probs.sum(axis=0)

            dh_next = probs @ params['W_hy'].T
            for step in reversed(range(16)):
                h_t = h_seq[:, step]
                dh = dh_next * (1 - h_t * h_t)
                if step > 0:
                    h_prev = h_seq[:, step-1]
                else:
                    h_prev = np.zeros((B, H), np.float32)
                emb = params['E'][x[:, step]]
                grads['W_xh'] += emb.T @ dh + L2 * params['W_xh']
                grads['W_hh'] += h_prev.T @ dh + L2 * params['W_hh']
                grads['b_h'] += dh.sum(axis=0)
                grads['E'][x[:, step]] += dh @ params['W_xh'].T
                dh_next = dh @ params['W_hh'].T

            t += 1
            for k in params:
                m, v = state[k]
                g = grads[k]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, d, E, H, C, then E (256*E), W_xh (E*H), W_hh (H*H), b_h (H), W_hy (H*C), b_y (C)
    magic = 0x524E4E01  # 'RNN1'
    out = struct.pack("<5i", magic, d, EMBED_DIM, H, C)
    out += params['E'].astype("<f4").tobytes()
    out += params['W_xh'].astype("<f4").tobytes()
    out += params['W_hh'].astype("<f4").tobytes()
    out += params['b_h'].astype("<f4").tobytes()
    out += params['W_hy'].astype("<f4").tobytes()
    out += params['b_y'].astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 +
        4L * 256 * E +
        4L * E * H +
        4L * H * H +
        4L * H +
        4L * H * C +
        4L * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E_emb = p; p += 256 * E;
    const float *W_xh = p; p += E * H;
    const float *W_hh = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *emb = malloc(E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            uint8_t byte = xi[step];
            const float *emb_row = E_emb + byte * E;
            // emb = emb_row
            memcpy(emb, emb_row, E * sizeof(float));
            // h_new = tanh(emb @ W_xh + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int e = 0; e < E; e++) sum += emb[e] * W_xh[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * W_hh[hh * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ W_hy + b_y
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
    return 0;
}
```