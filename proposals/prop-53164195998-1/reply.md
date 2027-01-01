```hypothesis
Family: label-proto (prototype-based classifier with learned diagonal metric).
Why: Optdigits has 64 ordinal pixel features with clear class prototypes (digit shapes). A small set of prototypes per class (3×10=30) captures intra-class variation (writing styles) better than linear models, while the diagonal metric weights discriminative pixels. Table-baked normalization and squared-distance gives O(d·K) inference (~1920 ops) far cheaper than GBDT (41k Ir/item). Expected: >0.980 dev accuracy at <10k Ir/item.
Failure mode: If prototypes collapse or metric learns noise, accuracy drops below label-mlp16 (0.9770).
```
```python
import json, math, struct, sys
import numpy as np

K_PER_CLASS = 3
SEED = 1
LR = 1e-2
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


def kmeans_plusplus(X, k, rng):
    n, d = X.shape
    centroids = np.zeros((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    dist2 = np.full(n, np.inf, dtype=np.float32)
    for i in range(1, k):
        d2 = ((X - centroids[i-1])**2).sum(axis=1)
        np.minimum(dist2, d2, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    X = X_bytes.astype(np.float32)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    X_norm = (X - mu) / sd

    K = K_PER_CLASS * C
    proto_pos = np.zeros((K, d), dtype=np.float32)
    proto_class = np.zeros(K, dtype=np.uint8)
    for c in range(C):
        Xc = X_norm[y == c]
        if len(Xc) == 0:
            continue
        centroids = kmeans_plusplus(Xc, K_PER_CLASS, rng)
        start = c * K_PER_CLASS
        proto_pos[start:start+K_PER_CLASS] = centroids
        proto_class[start:start+K_PER_CLASS] = c

    log_w = np.zeros(d, dtype=np.float32)
    bias = np.zeros(C, dtype=np.float32)
    params = [proto_pos, log_w, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def compute_scores(X_batch):
        b = X_batch.shape[0]
        diff = X_batch[:, None, :] - proto_pos[None, :, :]
        w = np.exp(log_w)
        dist2 = (diff**2 * w[None, None, :]).sum(axis=2)
        scores = np.zeros((b, C), dtype=np.float32)
        scores += bias[None, :]
        for k in range(K):
            c = proto_class[k]
            scores[:, c] -= dist2[:, k]
        return scores

    def loss_grad(X_batch, y_batch):
        b = X_batch.shape[0]
        scores = compute_scores(X_batch)
        scores_max = scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        probs /= b
        grad_bias = probs.sum(axis=0).astype(np.float32)
        grad_dist2 = np.zeros((b, K), dtype=np.float32)
        for k in range(K):
            c = proto_class[k]
            grad_dist2[:, k] = -probs[:, c]
        w = np.exp(log_w)
        diff = X_batch[:, None, :] - proto_pos[None, :, :]
        grad_diff = 2.0 * grad_dist2[:, :, None] * diff * w[None, None, :]
        grad_proto = -grad_diff.sum(axis=0).astype(np.float32)
        grad_w = (grad_diff * diff).sum(axis=(0,1)).astype(np.float32)
        grad_log_w = (grad_w * w).astype(np.float32)
        grad_proto += 2 * L2 * proto_pos
        grad_log_w += 2 * L2 * log_w
        return [grad_proto, grad_log_w, grad_bias], -np.log(probs[np.arange(b), y_batch] + 1e-12).mean()

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_norm[idx]
            yb = y[idx]
            grads, _ = loss_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    w = np.exp(log_w).astype(np.float32)
    z_table = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        vals = np.arange(256, dtype=np.float32)
        z_table[j] = (vals - mu[j]) / sd[j]
    table = np.zeros((d, 256, K), dtype=np.float32)
    for j in range(d):
        zj = z_table[j]
        diff = zj[:, None] - proto_pos[:, j][None, :]
        table[j] = (diff**2) * w[j]

    magic = 0x50524F54
    out = struct.pack("<4i", magic, d, K, C)
    out += table.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += proto_class.astype("<u1").tobytes()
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
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x50524F54) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights: invalid dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * K + 4L * C + K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *table = (const float *)(wb + 16);
    const float *bias = table + (long)d * 256 * K;
    const unsigned char *proto_class = (const unsigned char *)(bias + C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = calloc(K, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(dist, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *tj = table + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) dist[kk] += tj[kk];
        }
        memcpy(scores, bias, C * sizeof(float));
        for (int kk = 0; kk < K; kk++) {
            int c = proto_class[kk];
            scores[c] -= dist[kk];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```