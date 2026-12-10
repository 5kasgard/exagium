<!-- groq openai/gpt-oss-120b status=200 latency=6.52s -->

{
  "1": [
    {"item": "P26a", "why": "Fast replay fits per‑source survival ledger implementation"},
    {"item": "P26c", "why": "Provides execution engine for calibration registry routing"},
    {"item": "P26e", "why": "Can be adapted as discriminating‑test planner runner"}
  ],
  "2": [
    {"item": "P26c", "why": "Runs product tests for calibration registry components"},
    {"item": "P26e", "why": "Automates experiment‑selection workflow via script"}
  ],
  "3": [
    {"item": "P26a", "why": "Native settle engine underlies source‑bound ledger logic"},
    {"item": "P26c", "why": "Low‑level engine useful for calibration routing performance"},
    {"item": "P26e", "why": "Can replace Python planner with faster C implementation"}
  ],
  "4": [
    {"item": "P25", "why": "Datalog engine supplies query layer for knowledge‑store prototype"},
    {"item": "P26g", "why": "Enables independent‑source claim counting via logical rules"}
  ],
  "5": [
    {"item": "P25", "why": "Ledger core is the append‑only backbone for a Gnomon store"},
    {"item": "P26a", "why": "Provides event‑sourcing model for per‑source survival ledger"}
  ],
  "6": [
    {"item": "P25", "why": "FFI lets Python Forge code use Gnomon store without rewrite"},
    {"item": "K208", "why": "Can reuse JSON‑C ABI to parse proposal outputs in Python"},
    {"item": "K209", "why": "Provides fast ingestion of proposal rows via native calls"}
  ],
  "7": [
    {"item": "P25", "why": "SHA‑256 ensures tamper‑evident hashes for stored events"},
    {"item": "P26a", "why": "Hashing needed for source‑ledger integrity checks"}
  ],
  "8": [
    {"item": "P26g", "why": "Recall module implements BM25 search for claim provenance"},
    {"item": "P25", "why": "Provides searchable view over stored facts in the knowledge store"}
  ],
  "9": [
    {"item": "P25", "why": "Snapshot cache speeds up Gnomon store boot for the Forge"},
    {"item": "K217", "why": "Can use snapshots to avoid replay in redo‑arms experiment"}
  ],
  "10": [
    {"item": "P25", "why": "Canonical JSON guarantees deterministic hashes for ledger entries"},
    {"item": "K208", "why": "Strict JSON parser can be reused for proposal‑output parsing"},
    {"item": "K209", "why": "Ensures ingest validates JSON canonical form"}
  ],
  "11": [
    {"item": "P25", "why": "Core lib ties together ledger, store, and query components"},
    {"item": "Q92", "why": "Provides a reference implementation to verify current findings"}
  ],
  "12": [
    {"item": "P25", "why": "Log‑on‑disk format matches Gnomon’s store design"},
    {"item": "K208", "why": "Store parser can be adapted from Rust store implementation"},
    {"item": "K209", "why": "Ingestion logic aligns with Gnomon’s append‑only event model"}
  ]
}
