```hypothesis
Family: label-conv1d. A 1-layer 1D CNN (16 filters, kernel 7) with global average pooling and linear head. Captures local temporal patterns (spikes, frequency shifts) better than per-position linear model. Fails if anomalies require long-range dependencies beyond kernel size or if quantization noise overwhelms local features.
```
```python
import json, math, struct, sys
import numpy as np

F, K = 16, 7
LR, L2, BATCH, EPOCHS, SEED = 1e-3, 1e-4, 32, 50, 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N, d = X_bytes.shape
    C = card["classes"]
    assert d == 64 and C == 2

    # Decode quantized bytes back to approximate float values: (x+4)/8*255 -> x = byte/255*8 - 4
    X = (X_bytes.astype(np.float32) * (8.0/255.0) - 4.0)

    rng = np.random.default_rng(SEED)
    pad = K // 2

    # He initialization for ReLU
    scale = math.sqrt(6.0 / K)
    conv_w = rng.uniform(-scale, scale, (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    scale2 = math.sqrt(6.0 / F)
    fc_w = rng.uniform(-scale2, scale2, (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            B = len(idx)

            # Forward
            x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
            conv_out = np.zeros((B, 64, F), np.float32)
            for f in range(F):
                for kk in range(K):
                    conv_out[:, :, f] += x_pad[:, kk:kk+64] * conv_w[f, kk]
                conv_out[:, :, f] += conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=1)
            logits = pooled @ fc_w + fc_b

            # Softmax + CE gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            # Backward
            dfc_w = pooled.T @ dlogits
            dfc_b = dlogits.sum(axis=0)
            dpooled = dlogits @ fc_w.T

            drelu_out = dpooled[:, None, :] / 64.0
            dconv_out = drelu_out * (conv_out > 0)

            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            dx_pad = np.zeros_like(x_pad)
            for f in range(F):
                dconv_b[f] = dconv_out[:, :, f].sum()
                for kk in range(K):
                    dconv_w[f, kk] = np.sum(dconv_out[:, :, f] * x_pad[:, kk:kk+64])
                    dx_pad[:, kk:kk+64] += dconv_out[:, :, f, None] * conv_w[f, kk]

            dconv_w += L2 * conv_w
            dfc_w += L2 * fc_w

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights: magic, d, C, F, K, then conv_w, conv_b, fc_w, fc_b (all float32 LE)
    magic = 0x434E5631
    out = struct.pack("<5i", magic, d, C, F, K)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 7) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    if (nw != 20 + 4*((long)F*K + F + (long)F*C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = K / 2;
    float *x_pad = malloc((d + 2*pad) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < pad; j++) x_pad[j] = 0.0f;
        for (int j = 0; j < d; j++) x_pad[pad + j] = (xi[j] * (8.0f/255.0f)) - 4.0f;
        for (int j = 0; j < pad; j++) x_pad[d + pad + j] = 0.0f;

        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d; p++) {
                float val = conv_b[f];
                for (int kk = 0; kk < K; kk++) val += x_pad[p + kk] * conv_w[f * K + kk];
                conv_out[p*F + f] = val > 0.0f ? val : 0.0f;
            }
        }

        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[p*F + f];
            pooled[f] = sum / d;
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f*C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```