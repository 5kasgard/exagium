<!-- groq openai/gpt-oss-120b status=200 latency=8.36s -->

{
  "1": [
    {"item": "K71", "why": "Provides live person‑assistant loop needed for packet‑pilot experiment"},
    {"item": "K86", "why": "Generates telemetry packets for pilot producer workflow"},
    {"item": "P5d", "why": "Creates per‑prompt telemetry used by proposer's loop"}
  ],
  "2": [
    {"item": "P36", "why": "Calibrates view memory, needed for OS‑layer view handling"}
  ],
  "3": [
    {"item": "P5d", "why": "Models user situation for telemetry packets"},
    {"item": "P6", "why": "Supplies per‑item situation data for compartment connections"}
  ],
  "4": [
    {"item": "P36", "why": "Implements time‑aware view, supporting event‑spine view logic"}
  ],
  "5": [
    {"item": "K86", "why": "Memory tool for replaying recorded live histories in pilot"},
    {"item": "P5d", "why": "Enables per‑prompt memory access for telemetry"}
  ],
  "6": [
    {"item": "K86", "why": "Probes recorded histories to evaluate memory‑enabled vs disabled runs"},
    {"item": "P5d", "why": "Provides probe data for telemetry packet analysis"}
  ],
  "7": [
    {"item": "P5e", "why": "Trains cheap situation selector for staged proposal selection"},
    {"item": "P5c", "why": "Provides fast classifier to check cheapest accurate proposals"}
  ],
  "8": [
    {"item": "P36", "why": "Tests reach‑view impact on answer inclusion for view management"}
  ],
  "9": [
    {"item": "K202", "why": "Measures cost growth with memory, directly needed for anomaly_scale"},
    {"item": "Q101", "why": "Provides empirical cost/time data for GPU routing decisions"},
    {"item": "R148", "why": "Supplies scaling metrics for GPU qualification policy"},
    {"item": "R150", "why": "Feeds workload‑characteristic models used in routing rules"}
  ],
  "10": [
    {"item": "Q101", "why": "Benchmarks BEAM memory cost, informing GPU‑vs‑CPU routing"},
    {"item": "R148", "why": "Helps define multi‑level ladder policies based on BEAM costs"}
  ],
  "11": [
    {"item": "P14", "why": "Depth benchmark across hardware platforms informs three‑machine cost test"}
  ],
  "12": [
    {"item": "P5e", "why": "Learns from weak signals to improve staged proposal selection"}
  ]
}
