```hypothesis
Family: embedding-mlp3 (positional byte embeddings + 3-layer ReLU MLP with LayerNorm).
Why: Kneser-Ney excels at local statistics but cannot generalize across contexts. A 3-layer MLP on learned positional embeddings (16×256×64) captures longer-range compositional patterns in Tiny Shakespeare while staying within the 20 min/8 GiB train budget. LayerNorm stabilizes optimization on the small dataset.
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference > 50k Ir/item.
```

```python
"""embedding-mlp3: positional embeddings + 3-layer ReLU MLP with LayerNorm.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weight format (little-endian):
  magic(0x454D4C50), d, E, H1, H2, C (int32 x6)
  emb[d][256][E] (float32)
  ln0_scale[d*E], ln0_bias[d*E] (float32)
  W1[d*E][H1], b1[H1] (float32)
  ln1_scale[H1], ln1_bias[H1] (float32)
  W2[H1][H2], b2[H2] (float32)
  ln2_scale[H2], ln2_bias[H2] (float32)
  W3[H2][C], b3[C] (float32)
"""
import json, math, struct, sys

import numpy as np

E = 64          # embedding dim per position
H1 = 256        # first hidden layer
H2 = 256        # second hidden layer
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 200
EPS = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def layernorm_forward(x, scale, bias):
    # x: [N, D]
    mean = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    return (x - mean) / np.sqrt(var + EPS) * scale + bias

def layernorm_backward(dy, x, scale):
    # dy: [N, D], x: [N, D]
    N, D = x.shape
    mean = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    std_inv = 1.0 / np.sqrt(var + EPS)
    x_hat = (x - mean) * std_inv
    dscale = (dy * x_hat).sum(axis=0)
    dbias = dy.sum(axis=0)
    dx_hat = dy * scale
    dvar = (dx_hat * (x - mean) * -0.5 * std_inv**3).sum(axis=1, keepdims=True)
    dmean = (dx_hat * -std_inv).sum(axis=1, keepdims=True) + dvar * -2.0 * (x - mean).mean(axis=1, keepdims=True)
    dx = dx_hat * std_inv + dvar * 2.0 * (x - mean) / N + dmean / N
    return dx, dscale, dbias

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params
    emb = (rng.normal(0, 0.02, (d, 256, E)).astype(np.float32))
    ln0_scale = np.ones(d * E, np.float32)
    ln0_bias = np.zeros(d * E, np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H1)).astype(np.float32))
    b1 = np.zeros(H1, np.float32)
    ln1_scale = np.ones(H1, np.float32)
    ln1_bias = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2)).astype(np.float32))
    b2 = np.zeros(H2, np.float32)
    ln2_scale = np.ones(H2, np.float32)
    ln2_bias = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C)).astype(np.float32))
    b3 = np.zeros(C, np.float32)

    params = [emb, ln0_scale, ln0_bias, W1, b1, ln1_scale, ln1_bias, W2, b2, ln2_scale, ln2_bias, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(yb)

            # forward
            # embedding lookup: [B, d, E]
            emb_x = emb[np.arange(d)[:, None], xb.T].transpose(1, 0, 2)  # [B, d, E]
            x_flat = emb_x.reshape(B, d * E)                             # [B, d*E]
            x_ln0 = layernorm_forward(x_flat, ln0_scale, ln0_bias)       # [B, d*E]
            h1_pre = x_ln0 @ W1 + b1                                     # [B, H1]
            h1 = np.maximum(h1_pre, 0)                                   # ReLU
            h1_ln = layernorm_forward(h1, ln1_scale, ln1_bias)           # [B, H1]
            h2_pre = h1_ln @ W2 + b2                                     # [B, H2]
            h2 = np.maximum(h2_pre, 0)                                   # ReLU
            h2_ln = layernorm_forward(h2, ln2_scale, ln2_bias)           # [B, H2]
            logits = h2_ln @ W3 + b3                                     # [B, C]

            # softmax + cross-entropy grad
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                                       # [B, C]

            # backward
            grad_h2_ln = grad_logits @ W3.T                              # [B, H2]
            grad_W3 = h2_ln.T @ grad_logits + L2 * W3                    # [H2, C]
            grad_b3 = grad_logits.sum(axis=0)

            grad_h2, grad_ln2_scale, grad_ln2_bias = layernorm_backward(grad_h2_ln, h2, ln2_scale)
            grad_h2[h2_pre <= 0] = 0.0                                   # ReLU grad

            grad_W2 = h1_ln.T @ grad_h2 + L2 * W2
            grad_b2 = grad_h2.sum(axis=0)

            grad_h1_ln = grad_h2 @ W2.T
            grad_h1, grad_ln1_scale, grad_ln1_bias = layernorm_backward(grad_h1_ln, h1, ln1_scale)
            grad_h1[h1_pre <= 0] = 0.0

            grad_W1 = x_ln0.T @ grad_h1 + L2 * W1
            grad_b1 = grad_h1.sum(axis=0)

            grad_x_ln0 = grad_h1 @ W1.T
            grad_x_flat, grad_ln0_scale, grad_ln0_bias = layernorm_backward(grad_x_ln0, x_flat, ln0_scale)

            # emb grad: [d, 256, E]
            grad_emb = np.zeros_like(emb)
            grad_x_flat_3d = grad_x_flat.reshape(B, d, E)
            for j in range(d):
                bytes_j = xb[:, j]
                np.add.at(grad_emb[j], bytes_j, grad_x_flat_3d[:, j, :])

            grads = [grad_emb, grad_ln0_scale, grad_ln0_bias, grad_W1, grad_b1,
                     grad_ln1_scale, grad_ln1_bias, grad_W2, grad_b2,
                     grad_ln2_scale, grad_ln2_bias, grad_W3, grad_b3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x454D4C50  # 'EMLP'
    expected = 24 + 4 * (d * 256 * E + 2 * d * E + d * E * H1 + H1 + 2 * H1 + H1 * H2 + H2 + 2 * H2 + H2 * C + C)
    out = struct.pack("<6i", magic, d, E, H1, H2, C)
    out += emb.astype("<f4").tobytes()
    out += ln0_scale.astype("<f4").tobytes() + ln0_bias.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += ln1_scale.astype("<f4").tobytes() + ln1_bias.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += ln2_scale.astype("<f4").tobytes() + ln2_bias.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    if len(out) != expected:
        print(f"weight size mismatch: {len(out)} vs {expected}", file=sys.stderr)
        sys.exit(1)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* embedding-mlp3 inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weight format matches train.py. */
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

static void layernorm(const float *x, const float *scale, const float *bias, float *out, int D) {
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= D;
    for (int i = 0; i < D; i++) { float d = x[i] - mean; var += d * d; }
    var = var / D + 1e-5f;
    float std_inv = 1.0f / sqrtf(var);
    for (int i = 0; i < D; i++) out[i] = (x[i] - mean) * std_inv * scale[i] + bias[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x454D4C50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 24L + 4L * ((long)d * 256 * E + 2L * d * E + (long)d * E * H1 + H1 + 2L * H1 + (long)H1 * H2 + H2 + 2L * H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += (long)d * 256 * E;
    const float *ln0_scale = p; p += d * E;
    const float *ln0_bias = p; p += d * E;
    const float *W1 = p; p += (long)d * E * H1;
    const float *b1 = p; p += H1;
    const float *ln1_scale = p; p += H1;
    const float *ln1_bias = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *ln2_scale = p; p += H2;
    const float *ln2_bias = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf0 = malloc(sizeof(float) * d * E);
    float *buf1 = malloc(sizeof(float) * H1);
    float *buf2 = malloc(sizeof(float) * H2);
    float *buf3 = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup + concat
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(buf0 + j * E, e, sizeof(float) * E);
        }

        // layernorm0
        layernorm(buf0, ln0_scale, ln0_bias, buf0, d * E);

        // linear1 + ReLU
        for (int h = 0; h < H1; h++) {
            float sum = b1[h];
            const float *w = W1 + (long)h * d * E;  // column-major? train.py: W1[d*E][H1] row-major, so W1[input][h]
            for (int in = 0; in < d * E; in++) sum += buf0[in] * w[in];
            buf1[h] = sum > 0.0f ? sum : 0.0f;
        }

        // layernorm1
        layernorm(buf1, ln1_scale, ln1_bias, buf1, H1);

        // linear2 + ReLU
        for (int h = 0; h < H2; h++) {
            float sum = b2[h];
            const float *w = W2 + (long)h * H1;
            for (int in = 0; in < H1; in++) sum += buf1[in] * w[in];
            buf2[h] = sum > 0.0f ? sum : 0.0f;
        }

        // layernorm2
        layernorm(buf2, ln2_scale, ln2_bias, buf2, H2);

        // linear3 (output)
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            const float *w = W3 + (long)c * H2;
            for (int in = 0; in < H2; in++) sum += buf2[in] * w[in];
            buf3[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (buf3[c] > buf3[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```