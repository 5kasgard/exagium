```hypothesis
Family: label-gru (GRU with 32-dim embeddings, 64 hidden units). Why: Character-level language modeling benefits from sequential processing and distributed representations that generalize across similar contexts, unlike n-gram counting. A small GRU captures variable-range dependencies within the 16-byte window and learns smooth interpolation akin to Kneser-Ney but with neural generalization. Failure mode: If dev accuracy ≤ 0.5157, the 24k training items are insufficient to train recurrent weights reliably vs. Kneser-Ney's exact count-based estimation.
```

```python
import json, math, struct, sys
import numpy as np

D, H, C, CTX = 32, 64, 65, 16
SEED, LR, BATCH, EPOCHS, L2 = 1, 1e-3, 64, 20, 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    assert card["input"]["bytes"] == CTX and card["classes"] == C

    rng = np.random.default_rng(SEED)
    scale = lambda fan: math.sqrt(6.0 / fan)
    embed = (rng.uniform(-1,1,(256,D))*scale(256)).astype(np.float32)
    W_ir = (rng.uniform(-1,1,(D,H))*scale(D)).astype(np.float32); W_hr = (rng.uniform(-1,1,(H,H))*scale(H)).astype(np.float32); b_r = np.zeros(H,np.float32)
    W_iz = (rng.uniform(-1,1,(D,H))*scale(D)).astype(np.float32); W_hz = (rng.uniform(-1,1,(H,H))*scale(H)).astype(np.float32); b_z = np.zeros(H,np.float32)
    W_in = (rng.uniform(-1,1,(D,H))*scale(D)).astype(np.float32); W_hn = (rng.uniform(-1,1,(H,H))*scale(H)).astype(np.float32); b_n = np.zeros(H,np.float32)
    W_out = (rng.uniform(-1,1,(H,C))*scale(H)).astype(np.float32); b_out = np.zeros(C,np.float32)

    params = [embed, W_ir, W_hr, b_r, W_iz, W_hz, b_z, W_in, W_hn, b_n, W_out, b_out]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]; t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]; B = len(idx)

            h_seq = np.zeros((B, CTX+1, H), np.float32)
            r_seq = np.zeros((B, CTX, H), np.float32)
            z_seq = np.zeros((B, CTX, H), np.float32)
            n_seq = np.zeros((B, CTX, H), np.float32)
            xemb_seq = np.zeros((B, CTX, D), np.float32)

            h = np.zeros((B, H), np.float32)
            for step in range(CTX):
                xemb = embed[xb[:, step]]; xemb_seq[:, step] = xemb
                r = sigmoid(xemb @ W_ir + h @ W_hr + b_r); r_seq[:, step] = r
                z = sigmoid(xemb @ W_iz + h @ W_hz + b_z); z_seq[:, step] = z
                n = np.tanh(xemb @ W_in + r * (h @ W_hn) + b_n); n_seq[:, step] = n
                h = (1-z)*n + z*h; h_seq[:, step+1] = h

            logits = h @ W_out + b_out
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits); probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs; dlogits[np.arange(B), yb] -= 1.0; dlogits /= B

            dW_out = h.T @ dlogits; db_out = dlogits.sum(axis=0); dh = dlogits @ W_out.T

            dembed = np.zeros_like(embed)
            dW_ir = np.zeros_like(W_ir); dW_hr = np.zeros_like(W_hr); db_r = np.zeros_like(b_r)
            dW_iz = np.zeros_like(W_iz); dW_hz = np.zeros_like(W_hz); db_z = np.zeros_like(b_z)
            dW_in = np.zeros_like(W_in); dW_hn = np.zeros_like(W_hn); db_n = np.zeros_like(b_n)

            dh_next = np.zeros((B, H), np.float32)
            for step in reversed(range(CTX)):
                dh += dh_next
                h_prev = h_seq[:, step]
                r, z, n = r_seq[:, step], z_seq[:, step], n_seq[:, step]
                xemb = xemb_seq[:, step]

                dn = (1-z) * dh
                dz = (n - h_prev) * dh
                dh_prev = z * dh

                dn_net = (1 - n*n) * dn
                dW_in += xemb.T @ dn_net; db_n += dn_net.sum(axis=0)
                dxemb = dn_net @ W_in.T
                u = h_prev @ W_hn
                dr = u * dn_net
                du = r * dn_net
                dW_hn += h_prev.T @ du
                dh_prev += du @ W_hn.T

                dz_net = z * (1-z) * dz
                dW_iz += xemb.T @ dz_net; dW_hz += h_prev.T @ dz_net; db_z += dz_net.sum(axis=0)
                dxemb += dz_net @ W_iz.T; dh_prev += dz_net @ W_hz.T

                dr_net = r * (1-r) * dr
                dW_ir += xemb.T @ dr_net; dW_hr += h_prev.T @ dr_net; db_r += dr_net.sum(axis=0)
                dxemb += dr_net @ W_ir.T; dh_prev += dr_net @ W_hr.T

                np.add.at(dembed, xb[:, step], dxemb)
                dh = dh_prev
                dh_next = dh

            grads = [dembed, dW_ir, dW_hr, db_r, dW_iz, dW_hz, db_z, dW_in, dW_hn, db_n, dW_out, db_out]
            for p, g in zip(params, grads): g += L2 * p
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1*m[i] + (1-beta1)*g
                v[i] = beta2*v[i] + (1-beta2)*(g*g)
                m_hat = m[i] / (1 - beta1**t); v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x47525531
    header = struct.pack("<5i", magic, D, H, C, CTX)
    arrays = [embed, W_ir, W_hr, b_r, W_iz, W_hz, b_z, W_in, W_hn, b_n, W_out, b_out]
    data = b"".join(a.astype("<f4").tobytes() for a in arrays)
    open(sys.argv[4], "wb").write(header + data)

if __name__ == "__main__": main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f); return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k; return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3], CTX = hd[4];
    if (CTX != 16 || C != 65 || D != 32 || H != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long nfloats = 256*D + 3*(D*H + H*H) + 3*H + H*C + C;
    if (nw != 20 + nfloats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *p = (float *)(wb + 20);
    float *embed = p; p += 256*D;
    float *W_ir = p; p += D*H; float *W_hr = p; p += H*H; float *b_r = p; p += H;
    float *W_iz = p; p += D*H; float *W_hz = p; p += H*H; float *b_z = p; p += H;
    float *W_in = p; p += D*H; float *W_hn = p; p += H*H; float *b_n = p; p += H;
    float *W_out = p; p += H*C; float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n = malloc(H * sizeof(float));
    float *xemb = malloc(D * sizeof(float));
    float *tmp = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != CTX) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, CTX); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < CTX; step++) {
            const float *e = embed + xi[step] * D; memcpy(xemb, e, D * sizeof(float));
            for (int j = 0; j < H; j++) tmp[j] = b_r[j];
            for (int d = 0; d < D; d++) {
                float xd = xemb[d]; const float *w = W_ir + d * H;
                for (int j = 0; j < H; j++) tmp[j] += xd * w[j];
            }
            for (int j = 0; j < H; j++) {
                float sum = tmp[j]; const float *w = W_hr + j * H;
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * w[k2];
                r[j] = sigmoid(sum);
            }
            for (int j = 0; j < H; j++) tmp[j] = b_z[j];
            for (int d = 0; d < D; d++) {
                float xd = xemb[d]; const float *w = W_iz + d * H;
                for (int j = 0; j < H; j++) tmp[j] += xd * w[j];
            }
            for (int j = 0; j < H; j++) {
                float sum = tmp[j]; const float *w = W_hz + j * H;
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * w[k2];
                z[j] = sigmoid(sum);
            }
            for (int j = 0; j < H; j++) tmp[j] = b_n[j];
            for (int d = 0; d < D; d++) {
                float xd = xemb[d]; const float *w = W_in + d * H;
                for (int j = 0; j < H; j++) tmp[j] += xd * w[j];
            }
            for (int j = 0; j < H; j++) {
                float sum = 0; const float *w = W_hn + j * H;
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * w[k2];
                tmp[j] += r[j] * sum;
            }
            for (int j = 0; j < H; j++) n[j] = tanhf(tmp[j]);
            for (int j = 0; j < H; j++) h[j] = (1-z[j])*n[j] + z[j]*h[j];
        }
        memcpy(logits, b_out, C * sizeof(float));
        for (int j = 0; j < H; j++) {
            float hj = h[j]; const float *w = W_out + j * C;
            for (int c = 0; c < C; c++) logits[c] += hj * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```