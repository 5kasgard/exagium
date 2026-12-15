```hypothesis
Family: label-fm (Field-aware Factorization Machine on raw 14-byte fields, K=4).
Why: Adult has mixed ordinal/categorical fields with known interactions (e.g., education×occupation). FM captures all pairwise field interactions in O(d·K) time, much faster than GBT (7570 Ir/item) and more expressive than linear (0.8524). The 14-field structure is ideal for field-aware FM.
Failure mode: If interactions are negligible or ordinal quantization to 255 bins loses too much signal, accuracy stays ≤0.8524.
```
```python
import json, math, struct, sys
import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100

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
    types = card["input"]["types"]
    n = X.shape[0]
    is_ordinal = np.array([t == "ordinal" for t in types])
    
    ordinal_mean = np.zeros(d, np.float32)
    ordinal_std = np.ones(d, np.float32)
    for j in range(d):
        if is_ordinal[j]:
            v = X[:, j].astype(np.float32)
            ordinal_mean[j] = v.mean()
            ordinal_std[j] = v.std() or 1.0
    
    rng = np.random.default_rng(SEED)
    w0 = np.float32(0.0)
    w_field = []
    v_field = []
    for j in range(d):
        if is_ordinal[j]:
            w_field.append(np.float32(rng.normal(0, 0.01)))
            v_field.append(rng.normal(0, 0.01, K).astype(np.float32))
        else:
            w_field.append(rng.normal(0, 0.01, 256).astype(np.float32))
            v_field.append(rng.normal(0, 0.01, (256, K)).astype(np.float32))
    
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w = [np.zeros_like(w) for w in w_field]
    v_w = [np.zeros_like(w) for w in w_field]
    m_v = [np.zeros_like(v) for v in v_field]
    v_v = [np.zeros_like(v) for v in v_field]
    
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)
            
            scores = np.full(B, w0, np.float32)
            sum_v = np.zeros((B, K), np.float32)
            sum_v2 = np.zeros((B, K), np.float32)
            
            for j in range(d):
                if is_ordinal[j]:
                    x = (xb[:, j].astype(np.float32) - ordinal_mean[j]) / ordinal_std[j]
                    wj = w_field[j]
                    vj = v_field[j]
                    scores += x * wj
                    xv = x[:, None] * vj[None, :]
                    sum_v += xv
                    sum_v2 += xv * xv
                else:
                    b = xb[:, j]
                    wj = w_field[j]
                    vj = v_field[j]
                    scores += wj[b]
                    sum_v += vj[b]
                    sum_v2 += vj[b] * vj[b]
            
            for f in range(K):
                scores += 0.5 * (sum_v[:, f]**2 - sum_v2[:, f])
            
            p = 1.0 / (1.0 + np.exp(-scores))
            grad_score = p - yb.astype(np.float32)
            
            gw0 = grad_score.mean() + L2 * w0
            t += 1
            m_w0 = 0.9 * m_w0 + 0.1 * gw0
            v_w0 = 0.999 * v_w0 + 0.001 * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - 0.9**t)) / (np.sqrt(v_w0 / (1 - 0.999**t)) + 1e-8)
            
            for j in range(d):
                if is_ordinal[j]:
                    x = (xb[:, j].astype(np.float32) - ordinal_mean[j]) / ordinal_std[j]
                    wj = w_field[j]
                    vj = v_field[j]
                    gwj = np.mean(grad_score * x) + L2 * wj
                    dvj = np.mean(grad_score[:, None] * x[:, None] * (sum_v - x[:, None] * vj[None, :]), axis=0) + L2 * vj
                    
                    mj, vj_adam = m_w[j], v_w[j]
                    mj = 0.9 * mj + 0.1 * gwj
                    vj_adam = 0.999 * vj_adam + 0.001 * gwj * gwj
                    w_field[j] -= LR * (mj / (1 - 0.9**t)) / (np.sqrt(vj_adam / (1 - 0.999**t)) + 1e-8)
                    m_w[j], v_w[j] = mj, vj_adam
                    
                    for f in range(K):
                        mj_f, vj_f = m_v[j][f], v_v[j][f]
                        mj_f = 0.9 * mj_f + 0.1 * dvj[f]
                        vj_f = 0.999 * vj_f + 0.001 * dvj[f] * dvj[f]
                        v_field[j][f] -= LR * (mj_f / (1 - 0.9**t)) / (np.sqrt(vj_f / (1 - 0.999**t)) + 1e-8)
                        m_v[j][f], v_v[j][f] = mj_f, vj_f
                else:
                    b = xb[:, j]
                    unique_b, inv = np.unique(b, return_inverse=True)
                    gwj = np.zeros(256, np.float32)
                    dvj = np.zeros((256, K), np.float32)
                    for idx_cat, cat in enumerate(unique_b):
                        mask = (inv == idx_cat)
                        gs = grad_score[mask]
                        sv = sum_v[mask]
                        gwj[cat] = gs.mean() + L2 * w_field[j][cat]
                        dvj[cat] = np.mean(gs[:, None] * (sv - v_field[j][cat][None, :]), axis=0) + L2 * v_field[j][cat]
                    
                    for cat in unique_b:
                        mj, vj_adam = m_w[j][cat], v_w[j][cat]
                        mj = 0.9 * mj + 0.1 * gwj[cat]
                        vj_adam = 0.999 * vj_adam + 0.001 * gwj[cat] * gwj[cat]
                        w_field[j][cat] -= LR * (mj / (1 - 0.9**t)) / (np.sqrt(vj_adam / (1 - 0.999**t)) + 1e-8)
                        m_w[j][cat], v_w[j][cat] = mj, vj_adam
                        for f in range(K):
                            mj_f, vj_f = m_v[j][cat, f], v_v[j][cat, f]
                            mj_f = 0.9 * mj_f + 0.1 * dvj[cat, f]
                            vj_f = 0.999 * vj_f + 0.001 * dvj[cat, f] * dvj[cat, f]
                            v_field[j][cat, f] -= LR * (mj_f / (1 - 0.9**t)) / (np.sqrt(vj_f / (1 - 0.999**t)) + 1e-8)
                            m_v[j][cat, f], v_v[j][cat, f] = mj_f, vj_f
    
    out = bytearray()
    out += struct.pack("<4i", 0x464D31, d, K, 2)
    out += bytes([0 if t == "ordinal" else 1 for t in types])
    out += struct.pack("<f", w0)
    for j in range(d):
        if is_ordinal[j]:
            out += struct.pack("<ff", ordinal_mean[j], ordinal_std[j])
            out += struct.pack("<f", w_field[j])
            out += v_field[j].astype("<f4").tobytes()
        else:
            out += w_field[j].astype("<f4").tobytes()
            out += v_field[j].astype("<f4").tobytes()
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
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f