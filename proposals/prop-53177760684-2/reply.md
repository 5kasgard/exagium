```hypothesis
Family: moe-linear (Mixture of Linear Experts on summed feature embeddings). Each of 14 byte features maps to an 8-d embedding; embeddings are summed to an 8-d vector. A tiny gating network (8→16 ReLU→4 softmax) mixes 4 linear experts (8→2). This captures feature interactions via expert specialization while keeping inference at ~1500 ops/item. Trained end-to-end with Adam. Expect >0.868 dev accuracy at <3000 Ir/item. Fails if gating collapses to one expert or embeddings don't fit cache.
```
```python
import json, math, struct, sys

import numpy as np

E, K, H = 8, 4, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 128, 600000, 100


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
    rng = np.random.default_rng(SEED)

    emb = rng.normal(0, 1 / math.sqrt(E), size=(d, 256, E)).astype(np.float32)
    W_g1 = rng.normal(0, math.sqrt(2.0 / E), size=(E, H)).astype(np.float32)
    b_g1 = np.zeros(H, np.float32)
    W_g2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, K)).astype(np.float32)
    b_g2 = np.zeros(K, np.float32)
    W_e = rng.normal(0, math.sqrt(2.0 / E), size=(K, E, C)).astype(np.float32)
    b_e = np.zeros((K, C), np.float32)

    params = [emb, W_g1, b_g1, W_g2, b_g2, W_e, b_e]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        bs = X_batch.shape[0]
        emb_sum = np.zeros((bs, E), np.float32)
        for j in range(d):
            emb_sum += emb[j, X_batch[:, j]]
        h = emb_sum @ W_g1 + b_g1
        h = np.maximum(h, 0)
        gate_logits = h @ W_g2 + b_g2
        gate_logits -= gate_logits.max(axis=1, keepdims=True)
        gate = np.exp(gate_logits)
        gate /= gate.sum(axis=1, keepdims=True)
        expert_out = np.zeros((bs, K, C), np.float32)
        for k in range(K):
            expert_out[:, k] = emb_sum @ W_e[k] + b_e[k]
        logits = np.sum(gate[:, :, None] * expert_out, axis=1)
        return logits, emb_sum, h, gate, expert_out

    def backward(X_batch, y_batch, logits, emb_sum, h, gate, expert_out):
        bs = X_batch.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(bs), y_batch] -= 1.0
        grad_logits = probs / bs

        grad_expert_out = gate[:, :, None] * grad_logits[:, None, :]
        grad_gate = np.sum(expert_out * grad_logits[:, None, :], axis=2)

        grad_W_e = np.zeros_like(W_e)
        grad_b_e = np.zeros_like(b_e)
        for k in range(K):
            grad_W_e[k] = emb_sum.T @ grad_expert_out[:, k] + L2 * W_e[k]
            grad_b_e[k] = grad_expert_out[:, k].sum(axis=0)

        grad_gate_logits = gate * (grad_gate - np.sum(gate * grad_gate, axis=1, keepdims=True))
        grad_W_g2 = h.T @ grad_gate_logits + L2 * W_g2
        grad_b_g2 = grad_gate_logits.sum(axis=0)

        grad_h = grad_gate_logits @ W_g2.T
        grad_h[h <= 0] = 0
        grad_W_g1 = emb_sum.T @ grad_h + L2 * W_g1
        grad_b_g1 = grad_h.sum(axis=0)

        grad_emb_sum = grad_h @ W_g1.T
        for k in range(K):
            grad_emb_sum += grad_expert_out[:, k] @ W_e[k].T

        grad_emb = np.zeros_like(emb)
        for j in range(d):
            idx = X_batch[:, j]
            for e in range(E):
                grad_emb[j, :, e] += np.bincount(idx, weights=grad_emb_sum[:, e], minlength=256)
        grad_emb += L2 * emb

        return [grad_emb, grad_W_g1, grad_b_g1, grad_W_g2, grad_b_g2, grad_W_e, grad_b_e]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch, y_batch = X[idx], y[idx]
            logits, emb_sum, h, gate, expert_out = forward(X_batch)
            grads = backward(X_batch, y_batch, logits, emb_sum, h, gate, expert_out)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x4C454F4D
    header = struct.pack("<6i", magic, d, E, K, H, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W_g1.astype("<f4").tobytes()
    out += b_g1.astype("<f4").tobytes()
    out += W_g2.astype("<f4").tobytes()
    out += b_g2.astype("<f4").tobytes()
    out += W_e.astype("<f4").tobytes()
    out += b_e.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x4C454F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], H = hd[4], C = hd[5];
    if (d != 14 || C != 2 || K < 1 || K > 8 || E < 1 || E > 32 || H < 1 || H > 64) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24 + 4L * ((long)d * 256 * E + (long)E * H + H + (long)H * K + K + (long)K * E * C + (long)K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += (long)d * 256 * E;
    const float *W_g1 = p; p += (long)E * H;
    const float *b_g1 = p; p += H;
    const float *W_g2 = p; p += (long)H * K;
    const float *b_g2 = p; p += K;
    const float *W_e = p; p += (long)K * E * C;
    const float *b_e = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *h = malloc(sizeof(float) * H);
    float *gate_logits = malloc(sizeof(float) * K);
    float *gate = malloc(sizeof(float) * K);
    float *expert_out = malloc(sizeof(float) * K * C);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(emb_sum, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int e_idx = 0; e_idx < E; e_idx++) emb_sum[e_idx] += e[e_idx];
        }

        for (int u = 0; u < H; u++) {
            float sum = b_g1[u];
            for (int e_idx = 0; e_idx < E; e_idx++) sum += emb_sum[e_idx] * W_g1[(long)e_idx * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        for (int k_idx = 0; k_idx < K; k_idx++) {
            float sum = b_g2[k_idx];
            for (int u = 0; u < H; u++) sum += h[u] * W_g2[(long)u * K + k_idx];
            gate_logits[k_idx] = sum;
        }

        float max_logit = gate_logits[0];
        for (int k_idx = 1; k_idx < K; k_idx++) if (gate_logits[k_idx] > max_logit) max_logit = gate_logits[k_idx];
        float sum_exp = 0.0f;
        for (int k_idx = 0; k_idx < K; k_idx++) {
            gate[k_idx] = expf(gate_logits[k_idx] - max_logit);
            sum_exp += gate[k_idx];
        }
        for (int k_idx = 0; k_idx < K; k_idx++) gate[k_idx] /= sum_exp;

        for (int k_idx = 0; k_idx < K; k_idx++) {
            for (int c = 0; c < C; c++) {
                float sum = b_e[(long)k_idx * C + c];
                for (int e_idx = 0; e_idx < E; e_idx++) sum += emb_sum[e_idx] * W_e[((long)k_idx * E + e_idx) * C + c];
                expert_out[(long)k_idx * C + c] = sum;
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int k_idx = 0; k_idx < K; k_idx++) sum += gate[k_idx] * expert_out[(long)k_idx * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```