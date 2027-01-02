```hypothesis
Family: label-gam (Generalized Additive Model with per-feature lookup tables).
Why it should do well: The Adult data has 6 ordinal features quantized to 255 bins; label-linear models them with a single linear weight, missing non-linear trends (e.g., income vs age/hours). A GAM learns a separate weight per bin per class, capturing arbitrary univariate shapes while staying additive. The prior "gam" front achieved 0.8641 at ~447 instructions, nearly matching label-gbdt (0.8664) at 17x lower cost. This implementation uses the same one-hot encoding for all 14 features (256 values each), trained with Adam + L2, giving a convex problem and deterministic convergence.
Failure mode: If predictive power lies mainly in feature interactions (non-additive effects), accuracy will plateau below label-gbdt's 0.8664.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 0.03
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Weights: d x 256 x C (float32)
    W = np.zeros((d, 256, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    # Adam state
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (bs, d)
            yb = y[idx]          # (bs,)
            bs = len(yb)

            # Logits = bias + sum_j W[j, xb[:,j], :]
            logits = b.copy()
            for j in range(d):
                logits += W[j, xb[:, j], :]

            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad = probs / bs       # (bs, C)

            # Gradients
            gb = grad.sum(axis=0)
            gW = np.zeros_like(W)
            for j in range(d):
                np.add.at(gW[j], xb[:, j], grad)

            # L2 regularization
            gW += L2 * W
            gb += L2 * b

            # Adam update
            t += 1
            for param, g, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights: magic, d, C, W[d*256*C], b[C] (all little-endian)
    magic = 0x47414D31  # 'GAM1'
    out = struct.pack("<3i", magic, d, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x47414D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 12 + (long)d * 256 * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *W = (float *)(wb + 12);
    float *b = (float *)(wb + 12 + (long)d * 256 * C * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int j = 0; j < d; j++) {
            float *w = W + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```