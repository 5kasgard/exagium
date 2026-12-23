```hypothesis
The anomaly task involves temporal patterns (spikes, level shifts, frequency changes) that a linear model on per-sample z-scored features cannot capture well. A tiny 1D CNN with two convolutional layers (kernel=3, 8 filters each) and global average pooling learns local temporal features and should achieve higher accuracy than label-linear with only ~3k FLOPs/item. If dev accuracy does not exceed label-linear by at least 1%, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000
FILTERS = 8
KERNEL = 3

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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    X_f = X.astype(np.float32)
    mean = X_f.mean(axis=0)
    std = X_f.std(axis=0)
    std = np.maximum(std, 1e-8)
    X_norm = (X_f - mean) / std

    conv1_w = rng.normal(0, math.sqrt(2.0 / (KERNEL * 1)), size=(KERNEL, FILTERS)).astype(np.float32)
    conv1_b = np.zeros(FILTERS, np.float32)
    conv2_w = rng.normal(0, math.sqrt(2.0 / (KERNEL * FILTERS)), size=(KERNEL, FILTERS, FILTERS)).astype(np.float32)
    conv2_b = np.zeros(FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / FILTERS), size=(FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]
            yy = y[idx]
            b = x.shape[0]

            x_pad = np.pad(x, ((0,0),(1,1)), mode='constant')
            conv1_out = np.zeros((b, 64, FILTERS), np.float32)
            for i in range(64):
                conv1_out[:, i, :] = x_pad[:, i:i+KERNEL] @ conv1_w + conv1_b
            conv1_relu = np.maximum(conv1_out, 0)

            conv1_pad = np.pad(conv1_relu, ((0,0),(1,1),(0,0)), mode='constant')
            conv2_out = np.zeros((b, 64, FILTERS), np.float32)
            for i in range(64):
                conv2_out[:, i, :] = np.tensordot(conv1_pad[:, i:i+KERNEL, :], conv2_w, axes=([1,2],[0,1])) + conv2_b
            conv2_relu = np.maximum(conv2_out, 0)

            pool = conv2_relu.mean(axis=1)
            logits = pool @ fc_w + fc_b

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs.copy()
            dlogits[np.arange(b), yy] -= 1.0
            dlogits /= b

            dfc_w = pool.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T

            dconv2_relu = dpool[:, None, :] / 64
            dconv2_out = dconv2_relu * (conv2_out > 0)

            dconv2_b = dconv2_out.sum(axis=(0,1))
            dconv2_w = np.zeros_like(conv2_w)
            dconv1_relu = np.zeros_like(conv1_relu)
            for i in range(64):
                dconv2_w += np.einsum('bki,bo->kio', conv1_pad[:, i:i+KERNEL, :], dconv2_out[:, i, :])
                dconv1_relu[:, i:i+KERNEL, :] += np.einsum('kio,bo->bki', conv2_w, dconv2_out[:, i, :])

            dconv1_out = dconv1_relu * (conv1_out > 0)
            dconv1_b = dconv1_out.sum(axis=(0,1))
            dconv1_w = np.zeros_like(conv1_w)
            for i in range(64):
                dconv1_w += np.einsum('bk,bo->ko', x_pad[:, i:i+KERNEL], dconv1_out[:, i, :])

            dconv1_w += L2 * conv1_w
            dconv2_w += L2 * conv2_w

            grads = [dconv1_w, dconv1_b, dconv2_w, dconv2_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    version = 1
    header = struct.pack('<5i', magic, version, d, FILTERS, KERNEL)
    out = header
    out += mean.astype('<f4').tobytes()
    out += std.astype('<f4').tobytes()
    out += conv1_w.astype('<f4').tobytes()
    out += conv1_b.astype('<f4').tobytes()
    out += conv2_w.astype('<f4').tobytes()
    out += conv2_b.astype('<f4').tobytes()
    out += fc_w.astype('<f4').tobytes()
    out += fc_b.astype('<f4').tobytes()
    open(sys.argv[4], 'wb').write(out)

if __name__ == '__main__':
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int version = hd[1];
    int d = hd[2];
    int FILTERS = hd[3];
    int KERNEL = hd[4];
    if (d != 64 || FILTERS != 8 || KERNEL != 3 || version != 1) {
        fprintf(stderr, "unexpected header values\n"); return 3;
    }
    long expected = 20
        + (long)d * 4 * 2
        + (long)KERNEL * FILTERS * 4
        + (long)FILTERS * 4
        + (long)KERNEL * FILTERS * FILTERS * 4
        + (long)FILTERS * 4
        + (long)FILTERS * 2 * 4
        + 2 * 4;
    if (nw != expected) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected);
        return 3;
    }

    float *ptr = (float *)(wb + 20);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *conv1_w = ptr; ptr += KERNEL * FILTERS;
    float *conv1_b = ptr; ptr += FILTERS;
    float *conv2_w = ptr; ptr += KERNEL * FILTERS * FILTERS;
    float *conv2_b = ptr; ptr += FILTERS;
    float *fc_w = ptr; ptr += FILTERS * 2;
    float *fc_b = ptr; ptr += 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv1_out = malloc(64 * FILTERS * sizeof(float));
    float *conv2_out = malloc(64 * FILTERS * sizeof(float));
    float *pool = malloc(FILTERS * sizeof(float));
    float *logits = malloc(2 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float x_norm[64];
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int p = 0; p < 64; p++) {
            for (int f = 0; f < FILTERS; f++) {
                float sum = conv1_b[f];
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = p + kk - 1;
                    float val = (idx >= 0 && idx < 64) ? x_norm[idx] : 0.0f;
                    sum += val * conv1_w[kk * FILTERS + f];
                }
                conv1_out[p * FILTERS + f] = sum > 0 ? sum : 0;
            }
        }

        for (int p = 0; p < 64; p++) {
            for (int f_out = 0; f_out < FILTERS; f_out++) {
                float sum = conv2_b[f_out];
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = p + kk - 1;
                    if (idx >= 0 && idx < 64) {
                        for (int f_in = 0; f_in < FILTERS; f_in++) {
                            float val = conv1_out[idx * FILTERS + f_in];
                            sum += val * conv2_w[(kk * FILTERS + f_in) * FILTERS + f_out];
                        }
                    }
                }
                conv2_out[p * FILTERS + f_out] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < FILTERS; f++) {
            float sum = 0.0f;
            for (int p = 0; p < 64; p++) {
                sum += conv2_out[p * FILTERS + f];
            }
            pool[f] = sum / 64.0f;
        }

        for (int c = 0; c < 2; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < FILTERS; f++) {
                sum += pool[f] * fc_w[f * 2 + c];
            }
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(conv1_out);
    free(conv2_out);
    free(pool);
    free(logits);
    free(wb);
    if (x) free(x);
    return 0;
}
```