```hypothesis
Family: label-attnpool (single-head attention pooling over positional character embeddings).
Why: The 16-byte fixed context benefits from learned soft alignment over history positions, capturing variable-range dependencies like n-grams but with dense generalization; attention weighting adapts per context, outperforming fixed-order backoff on small data.
Failure: If dev accuracy ≤ 0.5157 (Kneser-Ney) or ns/item > 20000 (slower than label-gbdt).
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
D, H = 32, 128
LR, L2 = 1e-3, 1e-4
BATCH, EPOCHS = 64, 20
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16

    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_raw = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    X = byte_to_class[X_raw]
    y = byte_to_class[y_raw]
    assert (X < C).all() and (y < C).all()
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    E = (rng.normal(0, 0.1, (C, D))).astype(np.float32)
    Wq = (rng.normal(0, 0.1, (D, D))).astype(np.float32)
    Wk = (rng.normal(0, 0.1, (D, D))).astype(np.float32)
    Wv = (rng.normal(0, 0.1, (D, D))).astype(np.float32)
    W1 = (rng.normal(0, 0.1, (D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, 0.1, (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, Wq, Wk, Wv, W1, b1, W2, b2]
    m = [np.zeros_like(p, dtype=np.float64) for p in params]
    v = [np.zeros_like(p, dtype=np.float64) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (B, 16)
            yy = y[idx]         # (B,)
            B = len(yy)

            emb = E[x]          # (B, 16, D)
            q = emb[:, -1] @ Wq # (B, D)
            k = emb @ Wk        # (B, 16, D)
            v_ = emb @ Wv       # (B, 16, D)

            scores = np.sum(q[:, None, :] * k, axis=2)          # (B, 16)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            p = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (B, 16)

            c = np.sum(p[:, :, None] * v_, axis=1)              # (B, D)
            h_pre = c @ W1 + b1                                 # (B, H)
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2                                # (B, C)

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                                 # (B, C)

            dW2 = h.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ W2.T
            dh_pre = dh * (h_pre > 0)
            dW1 = c.T @ dh_pre + L2 * W1
            db1 = dh_pre.sum(axis=0)
            dc = dh_pre @ W1.T                                  # (B, D)

            dp = np.sum(dc[:, None, :] * v_, axis=2)            # (B, 16)
            dv = dc[:, None, :] * p[:, :, None]                 # (B, 16, D)

            ds = p * (dp - np.sum(p * dp, axis=1, keepdims=True)) # (B, 16)
            dq = np.sum(ds[:, :, None] * k, axis=1)             # (B, D)
            dk = ds[:, :, None] * q[:, None, :]                 # (B, 16, D)

            dWq = emb[:, -1].T @ dq + L2 * Wq
            dWk = np.sum(np.transpose(emb, (0,2,1)) @ dk, axis=0) + L2 * Wk
            dWv = np.sum(np.transpose(emb, (0,2,1)) @ dv, axis=0) + L2 * Wv

            demb = np.zeros_like(emb, dtype=np.float64)
            demb[:, -1] += dq @ Wq.T
            demb += dk @ Wk.T
            demb += dv @ Wv.T

            dE = np.zeros_like(E, dtype=np.float64)
            np.add.at(dE, x.ravel(), demb.reshape(-1, D))

            grads = [dE, dWq, dWk, dWv, dW1, db1, dW2, db2]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * g * g
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + EPS)).astype(np.float32)

    magic = 0x4154544E  # 'ATTN'
    header = struct.pack("<5i", magic, d, D, H, C)
    mapping_bytes = byte_to_class.tobytes()
    out = header + mapping_bytes
    for arr in params:
        out += arr.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    unsigned char *map = wb + 20;
    const float *E = (const float *)(map + 256);
    const float *Wq = E + (long)C * D;
    const float *Wk = Wq + (long)D * D;
    const float *Wv = Wk + (long)D * D;
    const float *W1 = Wv + (long)D * D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    long expected = 20 + 256 + 4L * ((long)C*D + 3L*D*D + (long)D*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * D);
    float *q = malloc(sizeof(float) * D);
    float *k_arr = malloc(sizeof(float) * d * D);
    float *v_arr = malloc(sizeof(float) * d * D);
    float *scores = malloc(sizeof(float) * d);
    float *p = malloc(sizeof(float) * d);
    float *c = malloc(sizeof(float) * D);
    float *h_pre = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            int idx = map[xi[j]];
            if (idx >= C) idx = 0;
            const float *e = E + (long)idx * D;
            memcpy(emb + j * D, e, sizeof(float) * D);
        }

        for (int u = 0; u < D; u++) {
            float sum = 0.0f;
            for (int v = 0; v < D; v++) sum += emb[(d-1)*D + v] * Wq[v*D + u];
            q[u] = sum;
        }

        for (int j = 0; j < d; j++) {
            for (int u = 0; u < D; u++) {
                float sum_k = 0.0f, sum_v = 0.0f;
                for (int v = 0; v < D; v++) {
                    float w = emb[j*D + v];
                    sum_k += w * Wk[v*D + u];
                    sum_v += w * Wv[v*D + u];
                }
                k_arr[j*D + u] = sum_k;
                v_arr[j*D + u] = sum_v;
            }
        }

        for (int j = 0; j < d; j++) {
            float sum = 0.0f;
            for (int u = 0; u < D; u++) sum += q[u] * k_arr[j*D + u];
            scores[j] = sum;
        }

        float max_s = scores[0];
        for (int j = 1; j < d; j++) if (scores[j] > max_s) max_s = scores[j];
        float sum_exp = 0.0f;
        for (int j = 0; j < d; j++) { p[j] = expf(scores[j] - max_s); sum_exp += p[j]; }
        for (int j = 0; j < d; j++) p[j] /= sum_exp;

        for (int u = 0; u < D; u++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += p[j] * v_arr[j*D + u];
            c[u] = sum;
        }

        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < D; v++) sum += c[v] * W1[v*H + u];
            h_pre[u] = sum;
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        for (int cls = 0; cls < C; cls++) {
            float sum = b2[cls];
            for (int u = 0; u < H; u++) sum += h[u] * W2[u*C + cls];
            logits[cls] = sum;
        }

        unsigned char best = 0;
        for (int cls = 1; cls < C; cls++) if (logits[cls] > logits[best]) best = (unsigned char)cls;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```