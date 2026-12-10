<!-- groq openai/gpt-oss-120b status=200 latency=7.9s -->

{
  "1": [],
  "2": [
    {"item": "K189", "why": "push_scale script mirrors push‑race retry handling"},
    {"item": "K86", "why": "provides scaling benchmark used by pilot producer"}
  ],
  "3": [
    {"item": "P28", "why": "views_qasper validates held‑out QASPER tasks for external evaluation"}
  ],
  "4": [
    {"item": "P20d", "why": "dynamic_budget implements per‑task budget shaping for worker‑size fitting"},
    {"item": "K216", "why": "enables measurement‑only 20‑item sample without model calls"},
    {"item": "Q101", "why": "budget rule informs cost‑justified GPU routing decisions"}
  ],
  "5": [
    {"item": "K71", "why": "live_toc reproduces live loop needed for packet‑pilot experiment"},
    {"item": "K86", "why": "captures telemetry packet similar to pilot producer output"},
    {"item": "P5d", "why": "closes proposer loop by emitting packet telemetry"}
  ],
  "6": [
    {"item": "K86", "why": "beam_openers indexes retrieval openers for pilot proposal inputs"}
  ],
  "7": [
    {"item": "P20f", "why": "calibrate bench acts as drift probe for per‑memory evaluation"},
    {"item": "Q100", "why": "identifies informative vs wasteful worker failures without model calls"}
  ],
  "8": [],
  "9": [
    {"item": "P28", "why": "multi bench merges weak signals across datasets for held‑out validation"},
    {"item": "Q99", "why": "supports multi‑round loop experiment via cross‑dataset signal aggregation"}
  ],
  "10": [
    {"item": "K127", "why": "projections compute difficulty AUC for cost/function measurement"},
    {"item": "P22", "why": "projects difficulty to rank items by info per cost"}
  ],
  "11": [
    {"item": "P20b", "why": "router predicts arm recall enabling demand‑ability IRT modeling"},
    {"item": "P20c", "why": "router selects best mechanism aligning with card‑based routing"},
    {"item": "Q101", "why": "router can enforce GPU‑only routing based on measured cost"}
  ],
  "12": [
    {"item": "P14", "why": "locomo recall across machines informs three‑machine cost ranking"},
    {"item": "P28", "why": "locomo benchmark serves as external held‑out task"}
  ]
}
