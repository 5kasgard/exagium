```hypothesis
Family: label-diff1 (first-difference augmented linear model). Adds 63 quantized first-difference features to the 64 raw bytes. Spikes produce sharp dipoles in differences (large +δ then -δ) that are position-invariant and linearly separable; frequency changes alter difference waveform statistics; level shifts remain visible in raw-byte means. Inference: 63 subtractions + 127 table lookups + adds (~2× label-linear cost). Fails if anomalies lack difference signatures (e.g., only slow drifts) or 64-bin quantization discards signal.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
BINS_DIFF = 64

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
    n, d = X.shape
    assert d == 64

    X_diff = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)
    diff_bins = np.clip((X_diff + 256) >> 3, 0, BINS_DIFF - 1).astype(np.int32)

    rng = np.random.default_rng(SEED)
    W_orig = rng.uniform(-0.01, 0.01, (d, 256, C)).astype(np.float32)
    W_diff = rng.uniform(-0.01, 0.01, (d - 1, BINS_DIFF, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    m_W_orig = np.zeros_like(W_orig); v_W_orig = np.zeros_like(W_orig)
    m_W_diff = np.zeros_like(W_diff); v_W_diff = np.zeros_like(W_diff)
    m_b = np.zeros_like(b); v_b = np.zeros_like(b)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            xd = diff_bins[idx]
            yy = y[idx]
            B = len(yy)

            logits = np.zeros((B, C), np.float32)
            for j in range(d):
                logits += W_orig[j, xb[:, j], :]
            for j in range(d - 1):
                logits += W_diff[j, xd[:, j], :]
            logits += b

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            grad_W_orig = np.zeros_like(W_orig)
            grad_W_diff = np.zeros_like(W_diff)
            grad_b = grad_logits.sum(axis=0)

            for j in range(d):
                np.add.at(grad_W_orig[j], xb[:, j], grad_logits)
            for j in range(d - 1):
                np.add.at(grad_W_diff[j], xd[:, j], grad_logits)

            grad_W_orig += L2 * W_orig
            grad_W_diff += L2 * W_diff
            grad_b += L2 * b

            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [
                (W_orig, grad_W_orig, m_W_orig, v_W_orig),
                (W_diff, grad_W_diff, m_W_diff, v_W_diff),
                (b, grad_b, m_b, v_b)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x44494631
    d_orig, d_diff = 64, 63
    H = 0
    expected_floats = d_orig * 256 * C + d_diff * BINS_DIFF * C + C
    expected_bytes = 24 + expected_floats * 4

    out = struct.pack("<6i", magic, d_orig, d_diff, BINS_DIFF, C, H)
    out += W_orig.astype("<f4").tobytes()
    out += W_diff.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    assert len(out) == expected_bytes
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
    if (nw < 24 || hd[0] != 0x44494631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_orig = hd[1], d_diff = hd[2], bins_diff = hd[3], C = hd[4], H = hd[5];
    if (d_orig != 64 || d_diff != 63 || C != 2 || H != 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d_orig * 256 * C + (long)d_diff * bins_diff * C + C;
    if (nw != 24 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_orig = (const float *)(hd + 6);
    const float *T_diff = T_orig + (long)d_orig * 256 * C;
    const float *b = T_diff + (long)d_diff * bins_diff * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < d_orig; j++) {
            const float *t = T_orig + ((long)j * 256 + xi[j]) * C;
            scores[0] += t[0]; scores[1] += t[1];
        }
        for (int j = 0; j < d_diff; j++) {
            int diff = (int)xi[j + 1] - (int)xi[j];
            int bin = (diff + 256) >> 3;
            if (bin < 0) bin = 0;
            else if (bin >= bins_diff) bin = bins_diff - 1;
            const float *t = T_diff + ((long)j * bins_diff + bin) * C;
            scores[0] += t[0]; scores[1] += t[1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```