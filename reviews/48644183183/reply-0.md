<!-- nvidia nvidia/nemotron-3-ultra-550b-a55b status=200 latency=112.92s -->

{
  "1": [
    {"item": "P25", "why": "Gnomon query engine is the candidate knowledge store for P11"},
    {"item": "P26", "why": "Direct audit target: query.rs implements core query/logic"},
    {"item": "P21", "why": "Graphs on demand from typed query answers with proofs"},
    {"item": "P6", "why": "Compartments and connections via event_visible/restrictions"},
    {"item": "K89", "why": "Ledger query for missing record results (last 2026-11-06)"},
    {"item": "P17", "why": "Capability map queries over abilities with evidence links"},
    {"item": "P42", "why": "Rank problem kinds by measured-result headroom via queries"},
    {"item": "P24", "why": "One engine: typed time-varying graph from query layer"}
  ],
  "2": [
    {"item": "P25", "why": "Schema defines claim/event vocabulary for knowledge store"},
    {"item": "P26", "why": "Direct audit target: schema.rs is the vocabulary authority"},
    {"item": "P40", "why": "Capability register needs schema for keys/accounts/alternatives"},
    {"item": "K89", "why": "Ledger entries require schema validation on ingest"},
    {"item": "P17", "why": "Living capability map uses statement kinds and origin status"}
  ],
  "3": [
    {"item": "P36", "why": "MCP server as event spine/agent thread interface"},
    {"item": "P20", "why": "Worker-aware orchestration via MCP tool calls"},
    {"item": "P31", "why": "Tier above free workers uses MCP for model access"},
    {"item": "P33", "why": "Key broker: frozen call layer via MCP writer identity"}
  ],
  "4": [
    {"item": "P25", "why": "Python doorway to Rust core for Forge integration"},
    {"item": "P26", "why": "Audit target: write gate and canonicalization logic"},
    {"item": "P96", "why": "Installable measuring core needs Python package entry"}
  ],
  "5": [
    {"item": "K127", "why": "Native checkers for proof-arm cost/function measurement"},
    {"item": "K135", "why": "Checker for minif2f prover candidate correctness"},
    {"item": "P34", "why": "Lean 4 deterministic checker pattern (registered writer)"},
    {"item": "P18", "why": "Jail assurance: checkers prove isolation/refusal properties"},
    {"item": "Q61", "why": "Seccomp allowlist checker from actual syscall traces"},
    {"item": "Q62", "why": "Confine mode checker for valgrind/rlimits gaps"},
    {"item": "Q64", "why": "Counter schema readability checker for old records"},
    {"item": "Q65", "why": "Sandbox checker for CPU contention/orphaned runs"},
    {"item": "K216", "why": "20-item redo sample needs exact measurement checkers"},
    {"item": "K217", "why": "redo_arms experiment uses checkers for objective pass"}
  ],
  "6": [
    {"item": "P20d", "why": "Three-tier context (Hot/Warm/Cold) shapes work to worker"},
    {"item": "P5d", "why": "Telemetry packet in prompt: parent stderr, instruction, cache"},
    {"item": "P20c", "why": "Cascade routing via consolidated context per tier"},
    {"item": "P31", "why": "Tier context consolidation for OpenRouter/Claude routing"}
  ],
  "7": [
    {"item": "P7f", "why": "Drill restructures full text into queryable store (ingest)"},
    {"item": "P7e", "why": "Source discovery/credibility via deterministic ingestion"},
    {"item": "P26a", "why": "Port RabbitHole SourceLedger: ingest.py pattern for survival"},
    {"item": "P26g", "why": "Independent supporting sources via provenance roots in ingest"},
    {"item": "K89", "why": "Ingest record results into ledger (4 entries missing)"},
    {"item": "P39", "why": "Export 67 claude.ai docs with provenance via ingest"},
    {"item": "P16", "why": "Consume external outputs: ingest published results as baselines"},
    {"item": "P7b", "why": "YouTube comments ingestion via API into claims"},
    {"item": "P7c", "why": "Headless-browser scraped pages ingested deterministically"}
  ],
  "8": [
    {"item": "P25", "why": "ctypes loader for Rust core in Forge environment"},
    {"item": "P26", "why": "Audit target: native library loading and ABI"},
    {"item": "P96", "why": "Installable core includes shared library distribution"}
  ],
  "9": [
    {"item": "P17", "why": "Situation model tracks abilities with evidence pointers"},
    {"item": "P20", "why": "Worker-aware orchestration via situation model"},
    {"item": "P20a", "why": "Worker cards: declared limits, measured outcomes, intervals"},
    {"item": "P20b", "why": "Task demand/IRT: difficulty and ability fitted together"},
    {"item": "P42", "why": "Evidence-based aiming via situation features/weights"},
    {"item": "P24", "why": "One engine: situation as typed time-varying graph"},
    {"item": "P23", "why": "Claims at volume: forecast from situation model"}
  ],
  "10": [
    {"item": "K127", "why": "Independent proof checking for each system on miniF2F"},
    {"item": "K135", "why": "Verify minif2f prover candidate proofs without trust"},
    {"item": "P34", "why": "Lean 4 kernel checker: Datalog proof verification pattern"},
    {"item": "Q74", "why": "Canonical JSON/SHA-256 fixes audit hash field-escaping bug"},
    {"item": "Q75", "why": "Byte-for-byte reproducibility via canonical hashing"},
    {"item": "P18", "why": "Jail assurance: prove isolation holds via proof checking"},
    {"item": "P19", "why": "Distillation: check same function at lower cost via proofs"},
    {"item": "K216", "why": "20-item redo sample: proof checking for measurement"},
    {"item": "K217", "why": "redo_arms: multi-round proof verification loop"}
  ],
  "11": [
    {"item": "P42", "why": "Rank problem kinds by headroom per compute (calibrated weights)"},
    {"item": "P22", "why": "Info-per-cost vs unlocks ordering via ranker signals"},
    {"item": "P26c", "why": "Port RabbitHole calibration registry and heterogeneous router"},
    {"item": "P26e", "why": "Port RabbitHole discriminating-test planner (experiment.py)"},
    {"item": "P5e", "why": "Staged selection: successive halving with e-value elimination"},
    {"item": "P20c", "why": "Cascade routing (cheap->strong->Claude) via ranker"},
    {"item": "P20b", "why": "IRT over worker tasks: difficulty/ability from weak signals"},
    {"item": "P23", "why": "False-discovery control and forecast on every plan"},
    {"item": "Q100", "why": "Rank worker failures by information vs waste content"}
  ],
  "12": [
    {"item": "Q74", "why": "RFC 8785 canonical JSON fixes audit hash escaping bug"},
    {"item": "Q75", "why": "Byte-for-byte weight reproducibility via canonical JSON"},
    {"item": "K127", "why": "Deterministic proof checking requires canonical serialization"},
    {"item": "P19", "why": "Distillation equivalence check via canonical representation"}
  ]
}
