```hypothesis
Factorization Machine (label-fm) with 8-dimensional embeddings per feature value. Adult income data benefits from pairwise interactions (e.g., education × occupation). A low-rank FM captures these efficiently and should surpass the linear baseline (0.8524) while keeping inference cost low (O(d·k) with d=14, k=8). Failure: dev accuracy ≤ 0.8524 or instructions/item > 1000.
```
```python
import json, math, struct, sys
import numpy as np

EMB_DIM = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    w0 = np.float32(0.0)
    linear_weights = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    embeddings = rng.normal(0, 0.01, size=(d, 256, EMB_DIM)).astype(np.float32)

    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_lin = np.zeros_like(linear_weights)
    v_lin = np.zeros_like(linear_weights)
    m_emb = np.zeros_like(embeddings)
    v_emb = np.zeros_like(embeddings)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            bs = len(idx)

            # Forward
            lin_term = np.sum(linear_weights[np.arange(d)[:,None], x_batch.T], axis=0)
            emb_batch = embeddings[np.arange(d)[:,None], x_batch.T].transpose(1,0,2)
            sum_v = np.sum(emb_batch, axis=1)
            sum_sq_v = np.sum(emb_batch**2, axis=1)
            fm_term = 0.5 * np.sum(sum_v**2 - sum_sq_v, axis=1)
            logits = w0 + lin_term + fm_term

            sigmoid = 1.0 / (1.0 + np.exp(-logits))
            grad_logits = (sigmoid - y_batch).astype(np.float32)

            grad_w0 = np.mean(grad_logits)
            grad_lin = np.zeros_like(linear_weights)
            for j in range(d):
                vals = x_batch[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        grad_lin[j, v] = np.mean(grad_logits[mask])
            grad_emb = np.zeros_like(embeddings)
            for b in range(bs):
                g = grad_logits[b]
                if g == 0:
                    continue
                x_ex = x_batch[b]
                for j in range(d):
                    v = x_ex[j]
                    grad_emb[j, v] += g * (sum_v[b] - embeddings[j, v])
            grad_emb /= bs

            grad_lin += L2 * linear_weights
            grad_emb += L2 * embeddings

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            w0 -= LR * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)

            m_lin = beta1 * m_lin + (1 - beta1) * grad_lin
            v_lin = beta2 * v_lin + (1 - beta2) * grad_lin * grad_lin
            linear_weights -= LR * (m_lin / (1 - beta1**t)) / (np.sqrt(v_lin / (1 - beta2**t)) + eps)

            m_emb = beta1 * m_emb + (1 - beta1) * grad_emb
            v_emb = beta2 * v_emb + (1 - beta2) * grad_emb * grad_emb
            embeddings -= LR * (m_emb / (1 - beta1**t)) / (np.sqrt(v_emb / (1 - beta2**t)) + eps)

    magic = 0x464D4C31
    out = struct.pack("<4i", magic, d, EMB_DIM, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += linear_weights.astype("<f4").tobytes()
    out += embeddings.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *lin = p + 1;
    const float *emb = lin + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float linear_term = 0.0f;
        for (int j = 0; j < k; j++) sum_v[j] = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear_term += lin[(long)j * 256 + v];
            const float *emb_jv = emb + ((long)j * 256 + v) * k;
            for (int j2 = 0; j2 < k; j2++) sum_v[j2] += emb_jv[j2];
        }
        float sum_sq_v = 0.0f, sum_v_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *emb_jv = emb + ((long)j * 256 + v) * k;
            for (int j2 = 0; j2 < k; j2++) {
                float e = emb_jv[j2];
                sum_sq_v += e * e;
            }
        }
        for (int j2 = 0; j2 < k; j2++) {
            float s = sum_v[j2];
            sum_v_sq += s * s;
        }
        float fm_term = 0.5f * (sum_v_sq - sum_sq_v);
        float score = w0 + linear_term + fm_term;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```