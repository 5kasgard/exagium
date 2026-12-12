```hypothesis
A Simple Recurrent Network (SRN) with tiny embeddings and hidden state can capture sequential character dependencies more effectively than fixed-window models. By processing the 16-byte context step-by-step with a 32-unit hidden layer and 16-dim embeddings, it models variable-length patterns like an n-gram but with neural generalization. Trained with Adam on all 24k sequences (deterministic, single-thread), it should exceed label-kn's 0.5157 dev accuracy while running far faster than kNN/GBDT. If dev accuracy stays ≤0.5157, the recurrence adds no value over n-grams here.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters (tuned on paper; deterministic)
E, H = 16, 32          # embedding dim, hidden size
LR, L2 = 1e-3, 1e-5    # Adam lr, weight decay
BATCH, EPOCHS = 64, 30
SEED = 1
CLIP = 1.0             # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    class_chars = card["class_chars"]
    # map byte value -> class index (0..C-1)
    byte2cls = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte2cls[ord(ch)] = idx

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # already class indices
    n = X_bytes.shape[0]

    # convert context bytes to class indices
    X = byte2cls[X_bytes]  # (n, 16) int64

    rng = np.random.default_rng(SEED)

    # initialize parameters
    scale = lambda fan_in, fan_out: math.sqrt(6.0 / (fan_in + fan_out))
    emb = (rng.uniform(-1, 1, (C, E)) * scale(C, E)).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (H, E)) * scale(E, H)).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * scale(H, H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.uniform(-1, 1, (C, H)) * scale(H, C)).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # one-hot for targets
    Y_onehot = np.eye(C, dtype=np.float32)[y]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, 16)
            yb = Y_onehot[idx]   # (b, C)
            b = xb.shape[0]

            # forward
            h = np.zeros((b, H), np.float32)
            hs = []              # store hidden states for backprop
            for step in range(16):
                x_emb = emb[xb[:, step]]          # (b, E)
                h = np.tanh(x_emb @ W_xh.T + h @ W_hh.T + b_h)
                hs.append(h.copy())
            logits = h @ W_hy.T + b_y             # (b, C)
            # stable softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # loss (cross-entropy)
            loss = -np.log(probs[np.arange(b), y[idx]] + 1e-12).mean()

            # backward
            dlogits = (probs - yb) / b            # (b, C)
            dW_hy = dlogits.T @ h + L2 * W_hy
            db_y = dlogits.sum(axis=0)
            dh = dlogits @ W_hy                   # (b, H)

            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            demb = np.zeros_like(emb)

            for step in reversed(range(16)):
                h_t = hs[step]
                dtanh = dh * (1.0 - h_t * h_t)    # (b, H)
                x_emb = emb[xb[:, step]]
                dW_xh += dtanh.T @ x_emb
                dW_hh += dtanh.T @ (hs[step - 1] if step > 0 else np.zeros((b, H), np.float32))
                db_h += dtanh.sum(axis=0)
                dx_emb = dtanh @ W_xh             # (b, E)
                # accumulate embedding gradients
                for i in range(b):
                    demb[xb[i, step]] += dx_emb[i]
                dh = dtanh @ W_hh                 # (b, H) for previous step

            dW_xh += L2 * W_xh
            dW_hh += L2 * W_hh

            grads = [demb, dW_xh, dW_hh, db_h, dW_hy, db_y]

            # gradient clipping
            norm = math.sqrt(sum(np.sum(g * g) for g in grads))
            if norm > CLIP:
                factor = CLIP / norm
                grads = [g * factor for g in grads]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights.bin
    # header: magic, E, H, C
    magic = 0x53524E31  # "SRN1"
    header = struct.pack("<4i", magic, E, H, C)
    # float32 arrays in order: emb, W_xh, W_hh, b_h, W_hy, b_y
    body = (emb.astype("<f4").tobytes() +
            W_xh.astype("<f4").tobytes() +
            W_hh.astype("<f4").tobytes() +
            b_h.astype("<f4").tobytes() +
            W_hy.astype("<f4").tobytes() +
            b_y.astype("<f4").tobytes())
    # uint8 byte2cls[256]
    body += byte2cls.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(header + body)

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
    if (nw < 16 || hd[0] != 0x53524E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || E < 1 || H < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    // expected size: header(16) + emb(C*E*4) + W_xh(H*E*4) + W_hh(H*H*4) + b_h(H*4) + W_hy(C*H*4) + b_y(C*4) + byte2cls(256)
    long expected = 16L +
        4L * ((long)C * E + (long)H * E + (long)H * H + H + (long)C * H + C) +
        256L;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *emb = p; p += (long)C * E;
    const float *W_xh = p; p += (long)H * E;
    const float *W_hh = p; p += (long)H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += (long)C * H;
    const float *b_y = p; p += C;
    const uint8_t *byte2cls = (const uint8_t *)p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *h_new = malloc(sizeof(float) * H);
    float *x_emb = malloc(sizeof(float) * E);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // init hidden state to zero
        memset(h, 0, sizeof(float) * H);

        for (int step = 0; step < 16; step++) {
            uint8_t cls = byte2cls[xi[step]];
            const float *e = emb + (long)cls * E;
            // x_emb = e
            memcpy(x_emb, e, sizeof(float) * E);
            // h_new = tanh(x_emb @ W_xh.T + h @ W_hh.T + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_xh[(long)j * E + k2];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[(long)j * H + k2];
                h_new[j] = tanhf(sum);
            }
            // swap
            float *tmp = h; h = h_new; h_new = tmp;
        }

        // logits = h @ W_hy.T + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)c * H + j];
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