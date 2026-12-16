```hypothesis
Family: label-fm (factorization machine). Character-level language modeling benefits from pairwise interactions between context positions. A factorization machine with rank-8 embeddings captures all pairwise position-byte interactions with O(d*k) parameters (d=16, k=8), far fewer than a full MLP. It should beat Kneser-Ney (0.5157) by learning soft interaction patterns beyond fixed n-grams. If dev accuracy <= 0.50, the model lacks capacity or overfits.
```

```python
import json, math, struct, sys
import numpy as np

K = 8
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
    class_chars = card["class_chars"]

    byte_to_class = np.full(256, -1, dtype=np.int8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx
    X_class = byte_to_class[X_bytes]
    assert (X_class >= 0).all()

    num_features = d * C
    feat_indices = X_class + np.arange(d) * C

    rng = np.random.default_rng(SEED)
    w = np.zeros(num_features, dtype=np.float32)
    v = rng.normal(0, 0.01, (num_features, K)).astype(np.float32)
    W_out = rng.normal(0, 0.01, (C, K + 1)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [w, v, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_class.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_feat = feat_indices[idx]
            batch_y = y[idx]
            B = len(idx)

            linear = np.sum(w[batch_feat], axis=1)
            v_batch = v[batch_feat]
            sum_v = np.sum(v_batch, axis=1)
            sum_v2 = np.sum(v_batch * v_batch, axis=1)
            interaction = 0.5 * (sum_v * sum_v - sum_v2)
            f = np.concatenate([linear[:, None], interaction], axis=1)
            scores = f @ W_out.T + b_out

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(B), batch_y] -= 1.0
            grad_scores /= B

            grad_f = grad_scores @ W_out
            grad_linear = grad_f[:, 0]
            grad_interaction = grad_f[:, 1:]

            grad_W_out = grad_scores.T @ f
            grad_b_out = grad_scores.sum(axis=0)

            grad_sum_v = grad_interaction * sum_v
            grad_sum_v2 = -0.5 * grad_interaction
            grad_v_batch = grad_sum_v[:, None, :] + 2.0 * v_batch * grad_sum_v2[:, None, :]

            grad_w = np.zeros_like(w)
            np.add.at(grad_w, batch_feat.ravel(), grad_linear.repeat(d))
            grad_v = np.zeros_like(v)
            np.add.at(grad_v, batch_feat.ravel(), grad_v_batch.reshape(-1, K))

            grad_w += L2 * w
            grad_v += L2 * v
            grad_W_out += L2 * W_out

            grads = [grad_w, grad_v, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_adam = state[i]
                m *= 0.9; m += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D31, d, C, K)
    out += byte_to_class.astype(np.int8).tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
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
    unsigned char *wdata = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wdata;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (d != 16 || C != 65 || K != 8) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int num_features = d * C;
    int8_t *byte_to_class = (int8_t *)(wdata + 16);
    float *w = (float *)(wdata + 16 + 256);
    float *v = w + num_features;
    float *W_out = v + (long)num_features * K;
    float *b_out = W_out + (long)C * (K + 1);
    long expected = 16 + 256 + (long)num_features * 4 + (long)num_features * K * 4 + (long)C * (K + 1) * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(K * sizeof(float));
    float *sum_v2 = malloc(K * sizeof(float));
    float *f = malloc((K + 1) * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = 0.0f;
        for (int j = 0; j < K; j++) { sum_v[j] = 0.0f; sum_v2[j] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int8_t cls = byte_to_class[xi[j]];
            if (cls < 0) { fprintf(stderr, "unknown byte %d at pos %d\n", xi[j], j); return 3; }
            int feat = j * C + cls;
            linear += w[feat];
            float *vfeat = v + (long)feat * K;
            for (int kk = 0; kk < K; kk++) {
                float val = vfeat[kk];
                sum_v[kk] += val;
                sum_v2[kk] += val * val;
            }
        }
        f[0] = linear;
        for (int kk = 0; kk < K; kk++) {
            f[1 + kk] = 0.5f * (sum_v[kk] * sum_v[kk] - sum_v2[kk]);
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            float *Wc = W_out + (long)c * (K + 1);
            for (int kk = 0; kk <= K; kk++) sum += Wc[kk] * f[kk];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```