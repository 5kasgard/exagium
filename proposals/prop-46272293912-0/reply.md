```hypothesis
Family: label-fm (Factorization Machine with rank-4 latent vectors). 
Why: Adult has strong pairwise interactions (e.g., education×occupation, marital×sex) that linear models miss. A rank-4 FM adds only 14×256×4 ≈ 14k extra parameters, capturing interactions via the efficient (∑v)²−∑v² trick, so inference stays near linear cost. 
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or instructions/item exceed 1000, the FM overhead isn't justified.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x464D0001, d, R, C
  float32 bias[C]
  float32 linear[d][256][C]
  float32 latent[d][256][R]
"""
import json, math, struct, sys
import numpy as np

R = 4                # latent rank
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 256
EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    latent = rng.normal(0, 0.01, (d, 256, R)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_lat, v_lat = np.zeros_like(latent), np.zeros_like(latent)
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            lin_part = np.zeros((bsz, C), np.float32)
            sum_v = np.zeros((bsz, R), np.float32)
            sum_v2 = np.zeros((bsz, R), np.float32)
            for j in range(d):
                xj = xb[:, j]
                lin_part += linear[j, xj]
                v = latent[j, xj]
                sum_v += v
                sum_v2 += v * v
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1, keepdims=True)  # (bsz,1)
            logits = bias + lin_part + inter

            # softmax + cross-entropy gradient
            max_logit = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # dL/dlogits

            # gradients
            g_bias = probs.sum(axis=0)
            g_lin = np.zeros_like(linear)
            g_lat = np.zeros_like(latent)

            for j in range(d):
                xj = xb[:, j]
                # linear gradient
                np.add.at(g_lin[j], xj, probs)
                # latent gradient: d inter / d v = sum_v - v
                v = latent[j, xj]
                dv = (sum_v - v) * probs[:, :, None]  # (bsz, R)
                np.add.at(g_lat[j], xj, dv)

            # L2 regularization
            g_lin += L2 * linear
            g_lat += L2 * latent

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            for param, grad, m, v in [
                (bias, g_bias, m_bias, v_bias),
                (linear, g_lin, m_lin, v_lin),
                (latent, g_lat, m_lat, v_lat)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, R, C)
    body = bias.astype("<f4").tobytes()
    body += linear.astype("<f4").tobytes()
    body += latent.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax). */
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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || R < 1) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 16L
        + 4L * C
        + 4L * (long)d * 256 * C
        + 4L * (long)d * 256 * R;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *latent = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * R);
    float *sum_v2 = malloc(sizeof(float) * R);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int r = 0; r < R; r++) { sum_v[r] = 0.0f; sum_v2[r] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin = linear + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) logits[c] += lin[c];

            const float *lat = latent + ((long)j * 256 + v) * R;
            for (int r = 0; r < R; r++) {
                float lv = lat[r];
                sum_v[r] += lv;
                sum_v2[r] += lv * lv;
            }
        }
        float inter = 0.0f;
        for (int r = 0; r < R; r++) inter += sum_v[r] * sum_v[r] - sum_v2[r];
        inter *= 0.5f;
        for (int c = 0; c < C; c++) logits[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```