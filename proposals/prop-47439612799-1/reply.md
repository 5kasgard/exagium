```hypothesis
We propose "label-rnn": a small recurrent neural network with byte embeddings (256x32), a single tanh hidden layer (64 units), and a softmax output (65 classes). The sequential processing captures local dependencies better than position-independent models, while parameter sharing across positions reduces overfitting. With ~30k parameters, inference fits in cache for low latency. If dev accuracy does not exceed 0.5157 (label‑kn), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split)
EMBED_DIM = 32
HIDDEN_DIM = 64
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 20
SEED = 1
L2 = 1e-5
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    C = card["classes"]
    V_in = 256  # input byte vocabulary

    rng = np.random.default_rng(SEED)
    # Xavier initialization
    scale_emb = math.sqrt(3.0 / EMBED_DIM)
    embed = rng.uniform(-scale_emb, scale_emb, (V_in, EMBED_DIM)).astype(np.float32)
    scale_x = math.sqrt(6.0 / (EMBED_DIM + HIDDEN_DIM))
    Wx = rng.uniform(-scale_x, scale_x, (HIDDEN_DIM, EMBED_DIM)).astype(np.float32)
    scale_h = math.sqrt(6.0 / (HIDDEN_DIM + HIDDEN_DIM))
    Wh = rng.uniform(-scale_h, scale_h, (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32)
    bh = np.zeros(HIDDEN_DIM, np.float32)
    scale_out = math.sqrt(6.0 / (HIDDEN_DIM + C))
    Wout = rng.uniform(-scale_out, scale_out, (C, HIDDEN_DIM)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [embed, Wx, Wh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(xb, yb):
        # xb: (B, d) uint8, yb: (B,) int64
        B = xb.shape[0]
        h = np.zeros((B, HIDDEN_DIM), np.float32)
        # store hidden states for BPTT
        hs = np.zeros((d, B, HIDDEN_DIM), np.float32)
        for step in range(d):
            e = embed[xb[:, step]]          # (B, EMBED_DIM)
            h = np.tanh(e @ Wx.T + h @ Wh.T + bh)
            hs[step] = h
        logits = h @ Wout.T + bout          # (B, C)
        # cross-entropy loss and gradient on logits
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        dlogits = probs
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B
        return loss, hs, dlogits

    def backward_batch(xb, hs, dlogits):
        B = xb.shape[0]
        grads = [np.zeros_like(p) for p in params]
        # output layer
        grads[4] = dlogits.T @ hs[-1]               # Wout
        grads[5] = dlogits.sum(axis=0)              # bout
        dh_next = dlogits @ Wout                    # (B, HIDDEN_DIM)
        # backprop through time
        for step in reversed(range(d)):
            h = hs[step]
            dh = dh_next * (1.0 - h * h)            # tanh derivative
            # bh
            grads[3] += dh.sum(axis=0)
            # Wh
            h_prev = hs[step-1] if step > 0 else np.zeros((B, HIDDEN_DIM), np.float32)
            grads[2] += dh.T @ h_prev
            # Wx
            e = embed[xb[:, step]]
            grads[1] += dh.T @ e
            # embed
            np.add.at(grads[0], xb[:, step], dh @ Wx)
            # propagate to previous step
            dh_next = dh @ Wh
        return grads

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH_SIZE):
            idx = order[s:s+BATCH_SIZE]
            xb, yb = X_bytes[idx], y[idx]
            loss, hs, dlogits = forward_batch(xb, yb)
            epoch_loss += loss * len(idx)
            batches += 1
            grads = backward_batch(xb, hs, dlogits)
            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)
        # optional: print progress

    # Pack weights
    magic = 0x524E4E01  # "RNN\1"
    header = struct.pack("<5i", magic, V_in, EMBED_DIM, HIDDEN_DIM, C)
    blob = header
    for p in params:
        blob += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int V_in = hd[1], EMBED_DIM = hd[2], HIDDEN_DIM = hd[3], C = hd[4];
    if (V_in != 256 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 +
        (size_t)V_in * EMBED_DIM * 4 +
        (size_t)HIDDEN_DIM * EMBED_DIM * 4 +
        (size_t)HIDDEN_DIM * HIDDEN_DIM * 4 +
        (size_t)HIDDEN_DIM * 4 +
        (size_t)C * HIDDEN_DIM * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *Wx = embed + (size_t)V_in * EMBED_DIM;
    const float *Wh = Wx + (size_t)HIDDEN_DIM * EMBED_DIM;
    const float *bh = Wh + (size_t)HIDDEN_DIM * HIDDEN_DIM;
    const float *Wout = bh + HIDDEN_DIM;
    const float *bout = Wout + (size_t)C * HIDDEN_DIM;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * HIDDEN_DIM);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, sizeof(float) * HIDDEN_DIM);
        for (int step = 0; step < 16; step++) {
            const float *e = embed + xi[step] * EMBED_DIM;
            // h = tanh(Wx * e + Wh * h + bh)
            float *newh = malloc(sizeof(float) * HIDDEN_DIM);
            for (int j = 0; j < HIDDEN_DIM; j++) {
                float sum = bh[j];
                for (int k = 0; k < EMBED_DIM; k++) sum += Wx[j * EMBED_DIM + k] * e[k];
                for (int k = 0; k < HIDDEN_DIM; k++) sum += Wh[j * HIDDEN_DIM + k] * h[k];
                newh[j] = tanhf(sum);
            }
            memcpy(h, newh, sizeof(float) * HIDDEN_DIM);
            free(newh);
        }
        // logits = Wout * h + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < HIDDEN_DIM; j++) sum += Wout[c * HIDDEN_DIM + j] * h[j];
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