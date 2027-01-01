```hypothesis
Family: label-conv1x1 (per-position 1x1 convolution + global max pool).
Why: Anomalies (spikes, level shifts, frequency changes) appear as localized or sustained deviations in the 64-sample sinusoid windows. A position-wise linear projection to 8 filters followed by ReLU and max pooling captures such patterns better than label-linear's global linear layer, while adding only ~0.5 MB weights and ~500 ops/item.
Failure: If dev accuracy ≤ label-linear, the anomalies are not position-specific or max pooling loses needed temporal context.
```

```python
import json, math, struct, sys, os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np

H = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    mean = X_bytes.mean(axis=0).astype(np.float64)
    std = X_bytes.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    z_table = ((np.arange(256, dtype=np.float64) - mean[:, None]) / std[:, None]).astype(np.float32)

    X_z = z_table[np.arange(d), X_bytes.T].T

    rng = np.random.default_rng(SEED)
    W1 = (rng.normal(0, np.sqrt(2.0 / d), size=(d, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, np.sqrt(2.0 / H), size=(H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_z[idx]
            yy = y[idx]
            B = len(yy)

            act = x[:, :, None] * W1[None, :, :] + b1
            h_relu = np.maximum(act, 0)
            max_act = h_relu.max(axis=1)
            logits = max_act @ W2 + b2

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            grad_W2 = max_act.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_max_act = grad_logits @ W2.T

            max_pos = h_relu.argmax(axis=1)
            grad_act = np.zeros_like(h_relu)
            for b in range(B):
                for h in range(H):
                    grad_act[b, max_pos[b, h], h] = grad_max_act[b, h]

            grad_W1 = (x[:, :, None] * grad_act).sum(axis=0) + L2 * W1
            grad_b1 = grad_act.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    T = (z_table[:, :, None] * W1[:, None, :]).astype(np.float32)
    magic = 0x434F4E31
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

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
    if (nw < 16 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64 || H != 8 || C != 2) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float max_act[8];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) max_act[h] = -FLT_MAX;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *t = T + ((long)j * 256 + v) * H;
            for (int h = 0; h < H; h++) {
                float val = t[h] + b1[h];
                if (val > 0.0f && val > max_act[h]) max_act[h] = val;
            }
        }
        scores[0] = b2[0];
        scores[1] = b2[1];
        for (int h = 0; h < H; h++) {
            float m = max_act[h];
            if (m == -FLT_MAX) m = 0.0f;
            scores[0] += m * W2[h * C + 0];
            scores[1] += m * W2[h * C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```