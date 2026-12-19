```hypothesis
Family: label-diffmlp. This task involves 64-sample quantized sinusoids where anomalies (spike, level shift, frequency change) manifest as deviations in local temporal structure. label-linear treats each sample independently, missing correlation patterns. label-diffmlp adds per-position first-difference features (63 dims) alongside raw bytes (64 dims), capturing slope and curvature changes that distinguish frequency shifts and spikes. A single ReLU layer (H=32) on 127 features should significantly improve accuracy over linear with minimal inference cost (~4k FLOPs/item). Failure mode: if anomalies are purely amplitude-based (level shift only), differences add noise and accuracy matches or slightly trails label-linear.
```
```python
"""label-diffmlp: MLP on raw bytes + first differences for anomaly detection on sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features: z-scored raw bytes (64) + z-scored first differences (63) = 127 dims.
One hidden ReLU layer (H=32), Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x4449464D, d, H, C, n_raw, n_diff; float32 raw_mean[d], raw_std[d], diff_mean[n_diff], diff_std[n_diff], W1[127][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4449464D  # "M F I D" little-endian for diffmlp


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
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # Compute first differences (n, 63)
    X_diff = X_bytes[:, 1:].astype(np.int16) - X_bytes[:, :-1].astype(np.int16)

    # Per-position z-scoring statistics on training data
    raw_mean = X_bytes.mean(axis=0).astype(np.float32)
    raw_std = X_bytes.std(axis=0).astype(np.float32)
    raw_std[raw_std == 0] = 1.0
    diff_mean = X_diff.mean(axis=0).astype(np.float32)
    diff_std = X_diff.std(axis=0).astype(np.float32)
    diff_std[diff_std == 0] = 1.0

    # Normalize
    X_raw_z = ((X_bytes - raw_mean) / raw_std).astype(np.float32)
    X_diff_z = ((X_diff - diff_mean) / diff_std).astype(np.float32)

    # Concatenate features: (n, 127)
    Z = np.concatenate([X_raw_z, X_diff_z], axis=1)
    k = Z.shape[1]  # 127

    rng = np.random.default_rng(SEED)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            # Forward
            h_pre = z @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)  # (B, C)

            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h_pre <= 0] = 0.0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Header: magic, d, H, C, n_raw, n_diff (6 int32 = 24 bytes)
    header = struct.pack("<6i", MAGIC, d, H, C, d, d - 1)
    out = bytearray(header)
    out += raw_mean.astype("<f4").tobytes()
    out += raw_std.astype("<f4").tobytes()
    out += diff_mean.astype("<f4").tobytes()
    out += diff_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diffmlp inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: z-scored raw (64) + z-scored first diff (63).
 * One ReLU layer (H=32) -> 2-class logits. Output: 1 byte class per record. */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    if (nw < 24 || hd[0] != 0x4449464D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], n_raw = hd[4], n_diff = hd[5];
    if (d != 64 || n_raw != 64 || n_diff != 63 || C != 2 || H != 32) {
        fprintf(stderr, "unexpected dims: d=%d H=%d C=%d n_raw=%d n_diff=%d\n", d, H, C, n_raw, n_diff); return 3;
    }
    size_t expected = 24
        + 4 * (n_raw + n_raw + n_diff + n_diff)
        + 4 * ((n_raw + n_diff) * H + H + H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *raw_mean = p; p += n_raw;
    const float *raw_std  = p; p += n_raw;
    const float *diff_mean = p; p += n_diff;
    const float *diff_std  = p; p += n_diff;
    const float *W1 = p; p += (n_raw + n_diff) * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * (n_raw + n_diff));
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Raw z-scored features
        for (int j = 0; j < n_raw; j++) {
            feat[j] = (xi[j] - raw_mean[j]) / raw_std[j];
        }
        // First difference z-scored features
        for (int j = 0; j < n_diff; j++) {
            int16_t diff = (int16_t)xi[j + 1] - (int16_t)xi[j];
            feat[n_raw + j] = (diff - diff_mean[j]) / diff_std[j];
        }

        // Hidden layer: ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < n_raw + n_diff; f++) {
                sum += feat[f] * W1[f * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```