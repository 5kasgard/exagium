```hypothesis
A shallow 1D CNN (temporal-conv) on per-position z-scored inputs captures local anomaly signatures (spikes, level-shift edges, frequency-change transients) that position-wise linear models miss. Global max-pooling aggregates the strongest anomaly response across the 64-sample window. With ~178 parameters (64 mean/std + 8×3 conv + 8 conv bias + 2×8 linear + 2 linear bias) it adds minimal cost over label-linear. If dev accuracy does not exceed ~0.988, the temporal inductive bias is insufficient for this anomaly mix.
```
```python
import json, math, struct, sys
import numpy as np

C_FILTERS = 8
KERNEL_SIZE = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    X = X_bytes.astype(np.float32)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1.0
    X_z = (X - means) / stds

    conv_w = (rng.uniform(-1, 1, (C_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(C_FILTERS, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, C_FILTERS)) * math.sqrt(6.0 / C_FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    pad = KERNEL_SIZE // 2

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_z[idx]
            yy = y[idx]
            B = x.shape[0]

            x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
            conv_out = np.zeros((B, d, C_FILTERS), np.float32)
            for f in range(C_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, f] += x_pad[:, k:k+d] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]

            h = np.maximum(conv_out, 0)
            pool = h.max(axis=1)

            logits = pool @ lin_w.T + lin_b

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            grad_lin_w = grad_logits.T @ pool + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)

            grad_pool = grad_logits @ lin_w

            argmax_pos = h.argmax(axis=1)
            grad_h = np.zeros_like(h)
            for b in range(B):
                for f in range(C_FILTERS):
                    grad_h[b, argmax_pos[b, f], f] = grad_pool[b, f]

            grad_conv = grad_h * (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(C_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = np.sum(x_pad[:, k:k+d] * grad_conv[:, :, f]) + L2 * conv_w[f, k]
                grad_conv_b[f] = np.sum(grad_conv[:, :, f])

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x54434E31
    out = struct.pack("<5i", magic, d, C_FILTERS, C, KERNEL_SIZE)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C_FILTERS = hd[2], C = hd[3], KERNEL_SIZE = hd[4];
    if (d != 64 || KERNEL_SIZE != 3 || C != 2 || C_FILTERS != 8) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    int pad = KERNEL_SIZE / 2;
    int expected = 20 + 4 * (2*d + C_FILTERS*KERNEL_SIZE + C_FILTERS + C*C_FILTERS + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %d\n", nw, expected); return 3; }

    const float *means = (const float *)(hd + 5);
    const float *stds = means + d;
    const float *conv_w = stds + d;
    const float *conv_b = conv_w + C_FILTERS * KERNEL_SIZE;
    const float *lin_w = conv_b + C_FILTERS;
    const float *lin_b = lin_w + C * C_FILTERS;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float x_z[64];
    float conv_out[64][8];
    float pool[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_z[j] = (xi[j] - means[j]) / stds[j];
        }

        for (int j = 0; j < d; j++) {
            for (int f = 0; f < C_FILTERS; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < KERNEL_SIZE; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) {
                        acc += x_z[idx] * conv_w[f * KERNEL_SIZE + kk];
                    }
                }
                conv_out[j][f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        for (int f = 0; f < C_FILTERS; f++) {
            float maxv = conv_out[0][f];
            for (int j = 1; j < d; j++) {
                if (conv_out[j][f] > maxv) maxv = conv_out[j][f];
            }
            pool[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < C_FILTERS; f++) {
                acc += pool[f] * lin_w[c * C_FILTERS + f];
            }
            scores[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```