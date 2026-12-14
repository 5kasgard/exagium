"""Plain-C cascade builder for optdigits: Stage-1 distilled MLP (1L f32) -> Stage-2 folded MLP (2L f32).

Reuses C preamble, float literal formatter, and valgrind counter harness from distill/optdigits.py.
"""
import os, sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from distill.optdigits import _C_PREAMBLE, _f32_lit, _fmt_f32  # noqa: E402


def emit_optdigits_cascade_c(
    stu_w1,
    stu_b1,
    stu_w2,
    stu_b2,
    t_w1,
    t_b1,
    t_w2,
    t_b2,
    t_w3,
    t_b3,
    tau,
    zero_skip=True,
):
    """Emit standalone plain-C cascade: Stage-1 student D -> Hs -> C, escalating to Stage-2 D -> H1 -> H2 -> C."""
    d, hs = len(stu_w1), len(stu_b1)
    c = len(stu_b2)
    h1, h2 = len(t_b1), len(t_b2)
    if len(t_w1) != d or len(t_b3) != c or c < 2:
        raise ValueError("dimension mismatch between stage-1 student and stage-2 teacher")

    arrays = f"""
static const float TAU_F = {_f32_lit(tau)};
static const float S_W1[{d * hs}] = {{{_fmt_f32([x for row in stu_w1 for x in row])}}};
static const float S_B1[{hs}] = {{{_fmt_f32(stu_b1)}}};
static const float S_W2[{hs * c}] = {{{_fmt_f32([x for row in stu_w2 for x in row])}}};
static const float S_B2[{c}] = {{{_fmt_f32(stu_b2)}}};

static const float T_W1[{d * h1}] = {{{_fmt_f32([x for row in t_w1 for x in row])}}};
static const float T_B1[{h1}] = {{{_fmt_f32(t_b1)}}};
static const float T_W2[{h1 * h2}] = {{{_fmt_f32([x for row in t_w2 for x in row])}}};
static const float T_B2[{h2}] = {{{_fmt_f32(t_b2)}}};
static const float T_W3[{h2 * c}] = {{{_fmt_f32([x for row in t_w3 for x in row])}}};
static const float T_B3[{c}] = {{{_fmt_f32(t_b3)}}};
"""

    s_l1 = (
        "            unsigned char px = xi[j];\n"
        + ("            if (px) {\n" if zero_skip else "")
        + "                const float pf = (float)px;\n"
        + f"                const float *w = S_W1 + j * {hs};\n"
        + f"                for (int u = 0; u < {hs}; u++) sa1[u] += pf * w[u];\n"
        + ("            }\n" if zero_skip else "")
    )
    t_l1 = (
        "            unsigned char px = xi[j];\n"
        + ("            if (px) {\n" if zero_skip else "")
        + "                const float pf = (float)px;\n"
        + f"                const float *w = T_W1 + j * {h1};\n"
        + f"                for (int u = 0; u < {h1}; u++) ta1[u] += pf * w[u];\n"
        + ("            }\n" if zero_skip else "")
    )

    return f"""{_C_PREAMBLE}{arrays}
int main(int argc, char **argv) {{
    if (argc != 4) {{ fprintf(stderr, "usage: infer weights.bin in.rec N\\n"); return 2; }}
    (void)argv[1];
    long nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {{
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != {d}) {{ fprintf(stderr, "item %ld is %u bytes, not {d}\\n", i, k); return 3; }}

        float sa1[{hs}], slog[{c}];
        for (int u = 0; u < {hs}; u++) sa1[u] = S_B1[u];
        for (int j = 0; j < {d}; j++) {{
{s_l1}        }}
        for (int m = 0; m < {c}; m++) slog[m] = S_B2[m];
        for (int u = 0; u < {hs}; u++) {{
            float hu = sa1[u];
            if (hu > 0.0f) {{
                const float *w = S_W2 + u * {c};
                for (int m = 0; m < {c}; m++) slog[m] += hu * w[m];
            }}
        }}
        unsigned char best = 0;
        float best_v = slog[0], second_v = -3.402823466e38f;
        for (int m = 1; m < {c}; m++) {{
            if (slog[m] > best_v) {{
                second_v = best_v;
                best_v = slog[m];
                best = (unsigned char)m;
            }} else if (slog[m] > second_v) {{
                second_v = slog[m];
            }}
        }}
        if ((best_v - second_v) >= TAU_F) {{
            put_rec(stdout, best);
            continue;
        }}

        float ta1[{h1}], ta2[{h2}], tlog[{c}];
        for (int u = 0; u < {h1}; u++) ta1[u] = T_B1[u];
        for (int j = 0; j < {d}; j++) {{
{t_l1}        }}
        for (int v = 0; v < {h2}; v++) ta2[v] = T_B2[v];
        for (int u = 0; u < {h1}; u++) {{
            float hu = ta1[u];
            if (hu > 0.0f) {{
                const float *w = T_W2 + u * {h2};
                for (int v = 0; v < {h2}; v++) ta2[v] += hu * w[v];
            }}
        }}
        for (int m = 0; m < {c}; m++) tlog[m] = T_B3[m];
        for (int v = 0; v < {h2}; v++) {{
            float hv = ta2[v];
            if (hv > 0.0f) {{
                const float *w = T_W3 + v * {c};
                for (int m = 0; m < {c}; m++) tlog[m] += hv * w[m];
            }}
        }}
        unsigned char tbest = 0;
        for (int m = 1; m < {c}; m++) if (tlog[m] > tlog[tbest]) tbest = (unsigned char)m;
        put_rec(stdout, tbest);
    }}
    free(x);
    return 0;
}}
"""


def student_margins_and_preds_numpy(w1, b1, w2, b2, X):
    """Evaluate 1-hidden-layer student in float32 and return (preds, top1_minus_top2_margins)."""
    import numpy as np

    w1_f = np.array(w1, dtype=np.float32)
    b1_f = np.array(b1, dtype=np.float32)
    w2_f = np.array(w2, dtype=np.float32)
    b2_f = np.array(b2, dtype=np.float32)
    a1 = X.astype(np.float32) @ w1_f + b1_f
    h1 = np.maximum(a1, np.float32(0.0))
    logits = h1 @ w2_f + b2_f
    preds = np.argmax(logits, axis=1).astype(np.int64)
    part = np.partition(logits, -2, axis=1)
    margins = (part[:, -1] - part[:, -2]).astype(np.float32)
    return preds.tolist(), margins.tolist()
