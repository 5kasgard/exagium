```hypothesis
Family: label-rnn (simple recurrent network with 128-dimensional embeddings and hidden state).
Reason: Character-level language modeling benefits from sequential processing of the 16-byte context; an RNN can capture dependencies beyond the fixed order of Kneser-Ney while remaining small enough for fast CPU inference.
Failure indicator: dev accuracy ≤ 0.5157 (label-kn) or inference cost (Ir/item) exceeding label-kn's 131k.
```

```python
"""label-rnn: simple RNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: byte embeddings (256x128) -> RNN (tanh, 128 hidden) -> linear (128->65).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  int32 magic=0x524E4E01, d=16, H=128, C=65
  float32 embed[256][H], W_xh[H][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C]
"""
import json, math, struct, sys

import numpy as np

H = 128
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    embed = (rng.uniform(-1, 1, (256, H)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [embed, W_xh, W_hh, b_h, W_hy, b_y]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass, store activations for BPTT
            h = np.zeros((B, H), np.float32)
            h_seq = np.zeros((B, d, H), np.float32)  # h at each step
            a_seq = np.zeros((B, d, H), np.float32)  # pre-tanh
            x_emb = np.zeros((B, d, H), np.float32)  # embedded inputs

            for step in range(d):
                x_emb[:, step, :] = embed[xb[:, step]]
                a = x_emb[:, step] @ W_xh.T + h @ W_hh.T + b_h
                a_seq[:, step] = a
                h = np.tanh(a)
                h_seq[:, step] = h

            logits = h @ W_hy.T + b_y
            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)

            # Gradients for output layer
            dW_hy = h.T @ dlogits + L2 * W_hy
            db_y = dlogits.sum(axis=0)

            # Backprop through time
            dh_next = dlogits @ W_hy
            dembed = np.zeros_like(embed)
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)

            for step in reversed(range(d)):
                h_t = h_seq[:, step]
                a_t = a_seq[:, step]
                x_t = x_emb[:, step]
                h_prev = h_seq[:, step - 1] if step > 0 else np.zeros((B, H), np.float32)

                dtanh = (1.0 - h_t * h_t) * dh_next
                dW_xh += x_t.T @ dtanh
                dW_hh += h_prev.T @ dtanh
                db_h += dtanh.sum(axis=0)

                # Gradient wrt embedding
                dx_t = dtanh @ W_xh
                dh_next = dtanh @ W_hh

                # Accumulate embedding gradients
                for b in range(B):
                    dembed[xb[b, step]] += dx_t[b]

            dW_xh = (dW_xh / B + L2 * W_xh).astype(np.float32)
            dW_hh = (dW_hh / B + L2 * W_hh).astype(np.float32)
            db_h = (db_h / B).astype(np.float32)
            dembed = (dembed / B + L2 * embed).astype(np.float32)
            dW_hy = dW_hy.astype(np.float32)
            db_y = db_y.astype(np.float32)

            grads = [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x524E4E01  # 'RNN1'
    out = struct.pack("<4i", magic, d, H, C)
    out += embed.astype("<f4").tobytes()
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
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format (little-endian):
 *   int32 magic=0x524E4E01, d=16, H=128, C=65
 *   float32 embed[256][H], W_xh[H][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C]
 */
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
    if (nw < 16 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || H != 128 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16L + 4L * (256L * H + (long)H * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *embed = p; p += 256 * H;
    const float *W_xh = p; p += H * H;
    const float *W_hh = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *emb = embed + xi[step] * H;
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < H; k2++) {
                    sum += emb[k2] * W_xh[j * H + k2];
                    sum += h[k2] * W_hh[j * H + k2];
                }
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