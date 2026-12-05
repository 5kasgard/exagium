```hypothesis
A single-layer recurrent network (Elman RNN) with shared input embeddings processes the 16-byte sequence step-by-step, capturing sequential dependencies that n-gram models approximate with large tables. The RNN's hidden state (size 64) summarizes the full context; a final affine layer predicts the next character. With 24k training sequences, a small RNN (embedding 32, hidden 64) has ~18k parameters, fitting easily in cache and allowing fast C inference. If dev accuracy does not exceed 0.5157, the model is likely under-capacity or under-trained for this task.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
EMB_DIM = 32
HIDDEN = 64
BATCH = 64
EPOCHS = 50
LR = 0.01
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    E  = rng.normal(0, 0.02, (256, EMB_DIM)).astype(np.float32)
    Wxh = rng.normal(0, 0.02, (HIDDEN, EMB_DIM)).astype(np.float32)
    Whh = rng.normal(0, 0.02, (HIDDEN, HIDDEN)).astype(np.float32)
    bh  = np.zeros(HIDDEN, np.float32)
    Why = rng.normal(0, 0.02, (C, HIDDEN)).astype(np.float32)
    by  = np.zeros(C, np.float32)

    params = [E, Wxh, Whh, bh, Why, by]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (b, 16)
            yb = y[idx]          # (b,)
            b = len(idx)

            # forward
            h = np.zeros((b, HIDDEN), np.float32)
            hs = [h.copy()]      # store h_0..h_15
            for step in range(d):
                e = E[xb[:, step]]                 # (b, EMB)
                h = np.tanh(e @ Wxh.T + h @ Whh.T + bh)
                hs.append(h.copy())
            logits = h @ Why.T + by                # (b, C)
            # softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient on logits
            dlogits = probs
            dlogits[np.arange(b), yb] -= 1.0
            dlogits /= b

            # backward
            dWhy = dlogits.T @ h
            dby  = dlogits.sum(axis=0)
            dh = dlogits @ Why

            dWxh = np.zeros_like(Wxh)
            dWhh = np.zeros_like(Whh)
            dbh  = np.zeros_like(bh)
            dE   = np.zeros_like(E)

            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur  = hs[step+1]
                e = E[xb[:, step]]
                dtanh = (1 - h_cur * h_cur) * dh
                dbh += dtanh.sum(axis=0)
                dWxh += dtanh.T @ e
                dWhh += dtanh.T @ h_prev
                de = dtanh @ Wxh
                np.add.at(dE, xb[:, step], de)
                dh = dtanh @ Whh

            grads = [dE, dWxh, dWhh, dbh, dWhy, dby]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * g * g
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # pack weights: magic, version, d, EMB, HIDDEN, C
    magic = 0x524E4E01
    out = struct.pack("<6i", magic, 1, d, EMB_DIM, HIDDEN, C)
    out += E.astype("<f4").tobytes()
    out += Wxh.astype("<f4").tobytes()
    out += Whh.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Why.astype("<f4").tobytes()
    out += by.astype("<f4").tobytes()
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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wdata = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wdata;
    if (hd[0] != 0x524E4E01 || hd[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    int d = hd[2], EMB = hd[3], HID = hd[4], C = hd[5];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    size_t expected = 24
        + 256L * EMB * 4
        + (long)HID * EMB * 4
        + (long)HID * HID * 4
        + (long)HID * 4
        + (long)C * HID * 4
        + (long)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *E   = p; p += 256 * EMB;
    const float *Wxh = p; p += HID * EMB;
    const float *Whh = p; p += HID * HID;
    const float *bh  = p; p += HID;
    const float *Why = p; p += C * HID;
    const float *by  = p;

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(HID, sizeof(float));
    float *h_new = malloc(HID * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *e = malloc(EMB * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, HID * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *emb = E + xi[step] * EMB;
            // h_new = tanh(emb @ Wxh.T + h @ Whh.T + bh)
            for (int j = 0; j < HID; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < EMB; k2++) sum += emb[k2] * Wxh[j * EMB + k2];
                for (int k2 = 0; k2 < HID; k2++) sum += h[k2] * Whh[j * HID + k2];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, HID * sizeof(float));
        }
        // logits = h @ Why.T + by
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < HID; j++) sum += h[j] * Why[c * HID + j];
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