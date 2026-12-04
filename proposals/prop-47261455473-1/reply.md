```hypothesis
We propose a simple recurrent neural network (RNN) with shared 256‑vocabulary embeddings, a single hidden layer of 128 tanh units, and a 65‑class softmax output. The RNN processes the 16‑byte context sequentially, learning distributed representations that generalize across similar character sequences. This should beat the interpolated Kneser‑Ney baseline (dev 0.5157) because neural embeddings capture sub‑word similarities that count‑based smoothing cannot. If dev accuracy does not exceed 0.5157, the model capacity or training regimen is insufficient for this dataset size.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters chosen on the tuning split (last 20% of train.in)
H = 128              # hidden size
LR = 1e-3            # learning rate
BATCH = 64           # minibatch size
SAMPLES = 600000     # total training samples (≈25 epochs on 24000 items)
L2 = 1e-5            # weight decay
SEED = 1             # deterministic seed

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
    d = card["input"]["bytes"]   # 16
    C = card["classes"]          # 65
    V = 256                      # input byte vocabulary

    train_in = read_records(sys.argv[2])
    train_key = read_records(sys.argv[3])
    N = len(train_in)

    X = np.zeros((N, d), dtype=np.uint8)
    for i, rec in enumerate(train_in):
        X[i] = np.frombuffer(rec, dtype=np.uint8)
    y = np.array([rec[0] for rec in train_key], dtype=np.int64)

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    scale = 0.1
    emb = rng.normal(0, scale, (V, H)).astype(np.float32)
    W_hh = rng.normal(0, 1.0/math.sqrt(H), (H, H)).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    W_out = rng.normal(0, 1.0/math.sqrt(H), (H, C)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [emb, W_hh, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        B = X_batch.shape[0]
        h = np.zeros((B, H), dtype=np.float32)
        h_seq = np.zeros((B, d+1, H), dtype=np.float32)
        h_seq[:, 0] = h
        for step in range(d):
            x = X_batch[:, step]
            e = emb[x]
            h = np.tanh(e + h @ W_hh.T + b_h)
            h_seq[:, step+1] = h
        logits = h @ W_out.T + b_out
        return logits, h_seq

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        logits, h_seq = forward(X_batch)
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()

        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        h_last = h_seq[:, -1]
        dW_out = h_last.T @ dlogits
        db_out = dlogits.sum(axis=0)
        dh = dlogits @ W_out

        dW_hh = np.zeros_like(W_hh)
        db_h = np.zeros_like(b_h)
        demb = np.zeros_like(emb)

        for step in reversed(range(d)):
            h_prev = h_seq[:, step]
            h_cur = h_seq[:, step+1]
            dtanh = dh * (1 - h_cur * h_cur)
            db_h += dtanh.sum(axis=0)
            dW_hh += dtanh.T @ h_prev
            dh = dtanh @ W_hh
            x = X_batch[:, step]
            np.add.at(demb, x, dtanh)

        # L2 regularization
        dW_out += L2 * W_out
        dW_hh += L2 * W_hh
        demb += L2 * emb
        return loss, [demb, dW_hh, db_h, dW_out, db_out]

    steps = 0
    max_steps = (SAMPLES + BATCH - 1) // BATCH
    while steps < max_steps:
        order = rng.permutation(N)
        for start in range(0, N, BATCH):
            if steps >= max_steps:
                break
            idx = order[start:start+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            _, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            steps += 1

    # Write weights.bin: magic, d, H, C, V, then float32 arrays
    magic = 0x524E4E01  # 'RNN\x01'
    out = struct.pack("<5i", magic, d, H, C, V)
    out += emb.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], V = hd[4];
    if (d != 16 || C != 65 || V != 256) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (V * H + H * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_hh = emb + V * H;
    const float *b_h = W_hh + H * H;
    const float *W_out = b_h + H;
    const float *b_out = W_out + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            unsigned char byte = xi[step];
            const float *e = emb + byte * H;
            for (int j = 0; j < H; j++) {
                float sum = b_h[j] + e[j];
                const float *W_row = W_hh + j * H;
                for (int k = 0; k < H; k++) sum += h[k] * W_row[k];
                h_new[j] = tanhf(sum);
            }
            float *tmp = h; h = h_new; h_new = tmp;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```