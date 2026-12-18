```hypothesis
Family: label-diff (linear on value + first/second differences).  
Why: Anomalies are local (spike, level shift, frequency change). First differences highlight spikes; second differences highlight level shifts. Per-position z-scoring on raw values, diffs, and diff2s gives 189 features. A linear model on these captures local temporal structure the per-position linear model misses, with only ~2× the FLOPs of label-linear.  
Fail signal: If dev accuracy ≤ label-linear, the per-position z-scored values already suffice or anomalies need longer-range context.
```
```python
"""label-diff: linear on per-position z-scored value, first diff, second diff.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44494646  # "DIFF" little-endian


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
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Compute statistics on training set
    X_f = X.astype(np.float32)
    mean_val = X_f.mean(axis=0)
    std_val = X_f.std(axis=0)
    std_val[std_val == 0] = 1.0

    diff = X_f[:, 1:] - X_f[:, :-1]  # (n, 63)
    mean_diff = diff.mean(axis=0)
    std_diff = diff.std(axis=0)
    std_diff[std_diff == 0] = 1.0

    diff2 = X_f[:, 2:] - 2 * X_f[:, 1:-1] + X_f[:, :-2]  # (n, 62)
    mean_diff2 = diff2.mean(axis=0)
    std_diff2 = diff2.std(axis=0)
    std_diff2[std_diff2 == 0] = 1.0

    # Build feature matrix
    Z_val = (X_f - mean_val) / std_val
    Z_diff = (diff - mean_diff) / std_diff
    Z_diff2 = (diff2 - mean_diff2) / std_diff2
    Z = np.concatenate([Z_val, Z_diff, Z_diff2], axis=1).astype(np.float32)  # (n, 189)
    k = Z.shape[1]
    assert k == 189

    # Train linear softmax with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    inv_std_val = (1.0 / std_val).astype(np.float32)
    inv_std_diff = (1.0 / std_diff).astype(np.float32)
    inv_std_diff2 = (1.0 / std_diff2).astype(np.float32)
    mean_val = mean_val.astype(np.float32)
    mean_diff = mean_diff.astype(np.float32)
    mean_diff2 = mean_diff2.astype(np.float32)
    W = W.astype(np.float32)
    b = b.astype(np.float32)

    # Pack: magic, n_val, n_diff, n_diff2, C,
    # mean_val[64], inv_std_val[64],
    # mean_diff[63], inv_std_diff[63],
    # mean_diff2[62], inv_std_diff2[62],
    # W[189][2] row-major, b[2]
    header = struct.pack("<5i", MAGIC, 64, 63, 62, C)
    body = (
        mean_val.tobytes() + inv_std_val.tobytes() +
        mean_diff.tobytes() + inv_std_diff.tobytes() +
        mean_diff2.tobytes() + inv_std_diff2.tobytes() +
        W.tobytes() + b.tobytes()
    )
    expected = 20 + 4 * (64*2 + 63*2 + 62*2 + 189*2 + 2)
    assert len(header) + len(body) == expected
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-diff inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_val = hd[1], n_diff = hd[2], n_diff2 = hd[3], C = hd[4];
    if (n_val != 64 || n_diff != 63 || n_diff2 != 62 || C != 2) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    int k = n_val + n_diff + n_diff2; // 189
    long expected = 20L + 4L * (2L*n_val + 2L*n_diff + 2L*n_diff2 + k*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean_val = p; p += n_val;
    const float *inv_std_val = p; p += n_val;
    const float *mean_diff = p; p += n_diff;
    const float *inv_std_diff = p; p += n_diff;
    const float *mean_diff2 = p; p += n_diff2;
    const float *inv_std_diff2 = p; p += n_diff2;
    const float *W = p; p += (long)k * C;
    const float *b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * k);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != (uint32_t)n_val) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, n_val); return 3; }

        // value features
        for (int j = 0; j < n_val; j++) {
            feat[j] = (xi[j] - mean_val[j]) * inv_std_val[j];
        }
        // first diff features
        for (int j = 0; j < n_diff; j++) {
            float d = (float)xi[j+1] - (float)xi[j];
            feat[n_val + j] = (d - mean_diff[j]) * inv_std_diff[j];
        }
        // second diff features
        for (int j = 0; j < n_diff2; j++) {
            float d2 = (float)xi[j+2] - 2.0f*(float)xi[j+1] + (float)xi[j];
            feat[n_val + n_diff + j] = (d2 - mean_diff2[j]) * inv_std_diff2[j];
        }

        // linear
        scores[0] = b[0];
        scores[1] = b[1];
        for (int j = 0; j < k; j++) {
            float f = feat[j];
            scores[0] += f * W[j*2 + 0];
            scores[1] += f * W[j*2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```