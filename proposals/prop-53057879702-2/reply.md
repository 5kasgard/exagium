```hypothesis
label-patchmlp: A patch-based MLP that divides the 8x8 image into 16 non-overlapping 2x2 patches, learns per-pixel embeddings summed within each patch, then classifies with a 1-hidden-layer MLP (256→32→10). Preserves local spatial structure (strokes, corners) lost by global sum-pooling in label-linear. Expected: >0.9791 dev accuracy at ~10k instructions/item. Fails if patch structure doesn't capture digit topology or overfits on 2867 samples.
```
```python
import json, math, struct, sys

import numpy as np

W = 16
H = 32
P = 16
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    patch_pixels = []
    for pi in range(4):
        for pj in range(4):
            pixels = [
                (2 * pi) * 8 + (2 * pj),
                (2 * pi) * 8 + (2 * pj + 1),
                (2 * pi + 1) * 8 + (2 * pj),
                (2 * pi + 1) * 8 + (2 * pj + 1)
            ]
            patch_pixels.append(pixels)
    patch_pixels = np.array(patch_pixels, dtype=np.int32)

    rng = np.random.default_rng(SEED)

    T = (rng.uniform(-1, 1, (d, 256, W)) * math.sqrt(6.0 / 256)).astype(np.float32)
    D = P * W
    if H:
        W2 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
        b2 = np.zeros(H, np.float32)
        W3 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b3 = np.zeros(C, np.float32)
        params = [T, W2, b2, W3, b3]
    else:
        W2 = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [T, W2, b2]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        B = X_batch.shape[0]
        emb = np.zeros((B, d, W), dtype=np.float32)
        for j in range(d):
            emb[:, j, :] = T[j, X_batch[:, j], :]
        patch_emb = np.zeros((B, P, W), dtype=np.float32)
        for p in range(P):
            patch_emb[:, p, :] = emb[:, patch_pixels[p], :].sum(axis=1)
        flat = patch_emb.reshape(B, D)
        if H:
            hidden = np.maximum(flat @ W2 + b2, 0)
            logits = hidden @ W3 + b3
        else:
            logits = flat @ W2 + b2
        return logits, flat, patch_emb, emb

    def softmax_grad(logits, y_batch):
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            logits, flat, patch_emb, emb = forward(X_batch)
            g_logits = softmax_grad(logits, y_batch)

            grads = [np.zeros_like(p) for p in params]

            if H:
                hidden = np.maximum(flat @ W2 + b2, 0)
                grads[3] = hidden.T @ g_logits + L2 * W3
                grads[4] = g_logits.sum(axis=0)
                g_hidden = g_logits @ W3.T
                g_hidden[hidden == 0] = 0
                grads[1] = flat.T @ g_hidden + L2 * W2
                grads[2] = g_hidden.sum(axis=0)
                g_flat = g_hidden @ W2.T
                g_patch = g_flat.reshape(B, P, W)
                g_emb = np.zeros((B, d, W), dtype=np.float32)
                for p in range(P):
                    for pix_idx in patch_pixels[p]:
                        g_emb[:, pix_idx, :] += g_patch[:, p, :]
                for j in range(d):
                    np.add.at(grads[0][j], X_batch[:, j], g_emb[:, j, :])
                grads[0] += L2 * T
            else:
                grads[1] = flat.T @ g_logits + L2 * W2
                grads[2] = g_logits.sum(axis=0)
                g_flat = g_logits @ W2.T
                g_patch = g_flat.reshape(B, P, W)
                g_emb = np.zeros((B, d, W), dtype=np.float32)
                for p in range(P):
                    for pix_idx in patch_pixels[p]:
                        g_emb[:, pix_idx, :] += g_patch[:, p, :]
                for j in range(d):
                    np.add.at(grads[0][j], X_batch[:, j], g_emb[:, j, :])
                grads[0] += L2 * T

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x50415443
    if H:
        header = struct.pack("<6i", magic, d, P, W, H, C)
        out = header + T.astype("<f4").tobytes()
        out += params[1].astype("<f4").tobytes()
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
        out += params[4].astype("<f4").tobytes()
    else:
        header = struct.pack("<6i", magic, d, P, W, 0, C)
        out = header + T.astype("<f4").tobytes()
        out += params[1].astype("<f4").tobytes()
        out += params[2].astype("<f4").tobytes()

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
    if (nw < 24 || hd[0] != 0x50415443) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], W = hd[3], H = hd[4], C = hd[5];
    if (d != 64 || P != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24 + 4L * d * 256 * W;
    if (H) {
        expected += 4L * (P * W * H + H + H * C + C);
    } else {
        expected += 4L * (P * W * C + C);
    }
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 6);
    const float *W2 = T + (long)d * 256 * W;
    const float *b2 = W2 + (long)(H ? P * W * H : P * W * C);
    const float *W3 = H ? b2 + H : NULL;
    const float *b3 = H ? W3 + (long)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *patch_acc = malloc(sizeof(float) * P * W);
    float *flat = malloc(sizeof(float) * P * W);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    int patch_pixels[16][4];
    for (int pi = 0; pi < 4; pi++) {
        for (int pj = 0; pj < 4; pj++) {
            int p = pi * 4 + pj;
            patch_pixels[p][0] = (2 * pi) * 8 + (2 * pj);
            patch_pixels[p][1] = (2 * pi) * 8 + (2 * pj + 1);
            patch_pixels[p][2] = (2 * pi + 1) * 8 + (2 * pj);
            patch_pixels[p][3] = (2 * pi + 1) * 8 + (2 * pj + 1);
        }
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int p = 0; p < P * W; p++) patch_acc[p] = 0.0f;

        for (int p = 0; p < P; p++) {
            for (int pix = 0; pix < 4; pix++) {
                int idx = patch_pixels[p][pix];
                uint8_t val = xi[idx];
                const float *t = T + ((long)idx * 256 + val) * W;
                float *pa = patch_acc + p * W;
                for (int w = 0; w < W; w++) pa[w] += t[w];
            }
        }

        memcpy(flat, patch_acc, sizeof(float) * P * W);

        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b2[h];
                for (int d = 0; d < P * W; d++) sum += flat[d] * W2[(long)d * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b3[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W3[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int d = 0; d < P * W; d++) sum += flat[d] * W2[(long)d * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```