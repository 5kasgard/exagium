```hypothesis
Family: cnn1d – a tiny 1D CNN (8 filters, kernel 5, global max‑pool, linear head).  
Why: anomalies are local (spikes, level shifts, frequency changes); a small CNN captures them with far fewer parameters than the linear one‑hot baseline, so it should be more accurate at similar or lower inference cost.  
Failure sign: dev accuracy ≤ 0.97 or instructions/item > 100k.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE, NUM_CLASSES = 8, 5, 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):                     # x: uint8 (N, 64) -> float32 [-1,1]
    return (x.astype(np.float32) - 127.5) / 127.5

def im2col(x, k):                     # (N, 64) -> (N, 64, k) with same padding
    pad = k // 2
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(xp, k, axis=1)

def forward(X, cw, cb, fw, fb):       # X: (N, 64)
    col = im2col(X, KERNEL_SIZE)                     # (N, 64, K)
    conv = np.einsum('njk,fk->njf', col, cw) + cb    # (N, 64, F)
    relu = np.maximum(conv, 0)
    pooled = np.max(relu, axis=1)                    # (N, F)
    logits = pooled @ fw + fb                        # (N, C)
    return logits, pooled, relu, col

def loss_grad(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1
    grad /= len(y)
    return loss, grad

def backward(gl, pooled, relu, col, fw, cw):
    N = gl.shape[0]
    gfw = pooled.T @ gl
    gfb = gl.sum(axis=0)
    gpooled = gl @ fw.T
    grelu = np.zeros_like(relu)
    max_idx = np.argmax(relu, axis=1)
    for n in range(N):
        for f in range(NUM_FILTERS):
            grelu[n, max_idx[n, f], f] = gpooled[n, f]
    gconv = grelu * (relu > 0)
    gcw = np.einsum('njf,njk->fk', gconv, col)
    gcb = gconv.sum(axis=(0,1))
    return gcw, gcb, gfw, gfb

def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y  = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = Xb.shape
    assert d == 64
    X = normalize(Xb)

    rng = np.random.default_rng(SEED)
    cw = rng.normal(0, np.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    cb = np.zeros(NUM_FILTERS, np.float32)
    fw = rng.normal(0, np.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, NUM_CLASSES)).astype(np.float32)
    fb = np.zeros(NUM_CLASSES, np.float32)

    params = [cw, cb, fw, fb]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, relu, col = forward(xb, cw, cb, fw, fb)
            _, gl = loss_grad(logits, yb)
            gcw, gcb, gfw, gfb = backward(gl, pooled, relu, col, fw, cw)
            gcw += L2 * cw
            gfw += L2 * fw
            grads = [gcw, gcb, gfw, gfb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                mhat = m[i] / (1 - 0.9 ** t)
                vhat = v[i] / (1 - 0.999 ** t)
                p -= LR * mhat / (np.sqrt(vhat) + 1e-8)

    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, NUM_CLASSES)
    out += cw.astype("<f4").tobytes()
    out += cb.astype("<f4").tobytes()
    out += fw.astype("<f4").tobytes()
    out += fb.astype("<f4").tobytes()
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || F != 8 || K != 5 || d != 64) { fprintf(stderr, "unexpected model dims\n"); return 3; }
    long expected = 20 + (F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *cw = (const float *)(hd + 5);
    const float *cb = cw + F*K;
    const float *fw = cb + F;
    const float *fb = fw + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float input[64];
    float pooled[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) input[j] = (xi[j] - 127.5f) / 127.5f;

        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int p = 0; p < d; p++) {
                float sum = cb[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p - K/2 + kk;
                    if (idx >= 0 && idx < d) sum += input[idx] * cw[f*K + kk];
                }
                float val = sum > 0 ? sum : 0;
                if (val > maxv) maxv = val;
            }
            pooled[f] = maxv;
        }

        float logits[2] = {fb[0], fb[1]};
        for (int f = 0; f < F; f++) {
            logits[0] += pooled[f] * fw[f*C + 0];
            logits[1] += pooled[f] * fw[f*C + 1];
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```