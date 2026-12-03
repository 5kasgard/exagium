```hypothesis
Family: label-srnn (Simple Recurrent Network). A shared byte embedding (256→32) feeds a 64-unit tanh RNN over the 16-byte context; final hidden state predicts 65 classes. Beats Kneser-Ney by learning distributed character representations that generalize across contexts and capture sequential dependencies beyond fixed n-grams. Fails if dev accuracy ≤ 0.52, showing recurrence adds no value for this short fixed window.
```

```python
import json, math, struct, sys

import numpy as np

EMB_DIM = 32
HIDDEN_DIM = 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    V = 256

    rng = np.random.default_rng(SEED)

    # Embeddings
    scale = math.sqrt(3.0 / EMB_DIM)
    E = rng.uniform(-scale, scale, (V, EMB_DIM)).astype(np.float32)

    # Input-to-hidden
    scale = math.sqrt(6.0 / (EMB_DIM + HIDDEN_DIM))
    W_xh = rng.uniform(-scale, scale, (EMB_DIM, HIDDEN_DIM)).astype(np.float32)

    # Hidden-to-hidden
    scale = math.sqrt(6.0 / (2 * HIDDEN_DIM))
    W_hh = rng.uniform(-scale, scale, (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32)
    b_h = np.zeros(HIDDEN_DIM, np.float32)

    # Hidden-to-output
    scale = math.sqrt(6.0 / (HIDDEN_DIM + C))
    W_hy = rng.uniform(-scale, scale, (HIDDEN_DIM, C)).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [E, W_xh, W_hh, b_h, W_hy, b_y]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            h = np.zeros((B, HIDDEN_DIM), np.float32)
            h_states = np.zeros((B, d, HIDDEN_DIM), np.float32)

            for t in range(d):
                emb = E[x_batch[:, t]]
                h = np.tanh(emb @ W_xh + h @ W_hh + b_h)
                h_states[:, t] = h

            logits = h @ W_hy + b_y
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            probs /= B

            grad_W_hy = h_states[:, -1].T @ probs
            grad_b_y = probs.sum(axis=0)

            dh = probs @ W_hy.T

            grad_W_xh = np.zeros_like(W_xh)
            grad_W_hh = np.zeros_like(W_hh)
            grad_b_h = np.zeros_like(b_h)
            grad_E = np.zeros_like(E)

            for t in reversed(range(d)):
                h_t = h_states[:, t]
                h_prev = h_states[:, t - 1] if t > 0 else np.zeros((B, HIDDEN_DIM))
                x_t = x_batch[:, t]

                dtanh = (1 - h_t * h_t) * dh

                grad_W_xh += E[x_t].T @ dtanh
                grad_W_hh += h_prev.T @ dtanh
                grad_b_h += dtanh.sum(axis=0)

                demb = dtanh @ W_xh.T
                np.add.at(grad_E, x_t, demb)

                dh = dtanh @ W_hh.T

            grad_W_xh += L2 * W_xh
            grad_W_hh += L2 * W_hh
            grad_b_h += L2 * b_h
            grad_W_hy += L2 * W_hy
            grad_b_y += L2 * b_y
            grad_E += L2 * E

            grads = [grad_E, grad_W_xh, grad_W_hh, grad_b_h, grad_W_hy, grad_b_y]

            t_step = epoch * (n // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t_step)
                v_hat = v / (1 - 0.999 ** t_step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x53524E4E
    out = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN_DIM, C)
    out += E.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x53524E4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], EMB_DIM = hd[2], HIDDEN_DIM = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 20 + 4L * (256 * EMB_DIM + EMB_DIM * HIDDEN_DIM + HIDDEN_DIM * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += 256 * EMB_DIM;
    const float *W_xh = p; p += EMB_DIM * HIDDEN_DIM;
    const float *W_hh = p; p += HIDDEN_DIM * HIDDEN_DIM;
    const float *b_h = p; p += HIDDEN_DIM;
    const float *W_hy = p; p += HIDDEN_DIM * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(HIDDEN_DIM, sizeof(float));
    float *h_new = malloc(HIDDEN_DIM * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *emb = malloc(EMB_DIM * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, HIDDEN_DIM * sizeof(float));

        for (int t = 0; t < d; t++) {
            const float *e = E + xi[t] * EMB_DIM;
            memcpy(emb, e, EMB_DIM * sizeof(float));

            for (int j = 0; j < HIDDEN_DIM; j++) {
                float sum = b_h[j];
                for (int k = 0; k < EMB_DIM; k++) sum += emb[k] * W_xh[k * HIDDEN_DIM + j];
                for (int k = 0; k < HIDDEN_DIM; k++) sum += h[k] * W_hh[k * HIDDEN_DIM + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, HIDDEN_DIM * sizeof(float));
        }

        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < HIDDEN_DIM; j++) sum += h[j] * W_hy[j * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```