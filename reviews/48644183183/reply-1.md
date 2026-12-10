<!-- groq openai/gpt-oss-120b status=200 latency=11.2s -->

{
  "1": [
    {"item": "P25", "why": "Core query engine over Gnomon ledger enables knowledge‑store implementation."},
    {"item": "P26", "why": "Provides query access to audit proven claims against the queue."},
    {"item": "P21", "why": "Extracts on‑demand graphs from the record via queries."},
    {"item": "Q89", "why": "Finds missing ledger entries by querying stored facts."},
    {"item": "Q64", "why": "Detects old records unreadable due to schema changes."},
    {"item": "Q93", "why": "Parses workflow evidence into structured rows for analysis."}
  ],
  "2": [
    {"item": "P25", "why": "Defines claim schema used by the Gnomon knowledge store."},
    {"item": "P26", "why": "Supplies claim definitions for audit of Gnomon parts."},
    {"item": "P23", "why": "Specifies claim types for volume‑based tracking."},
    {"item": "Q36", "why": "Validates claim bodies against the official schema."},
    {"item": "Q64", "why": "Identifies records that fail current schema validation."}
  ],
  "3": [
    {"item": "P25", "why": "MCP server exposes Gnomon store to external tools."},
    {"item": "P26", "why": "Provides API endpoint for audit queries over Gnomon data."}
  ],
  "4": [
    {"item": "P25", "why": "Python gateway gives safe access to the Rust core for integration."}
  ],
  "5": [
    {"item": "P23", "why": "Native checkers enforce exact claim validation without model reliance."},
    {"item": "Q36", "why": "Ensures arithmetic and factual claims meet deterministic checks."},
    {"item": "Q92", "why": "Verifies open findings without invoking models."}
  ],
  "6": [],
  "7": [
    {"item": "K208", "why": "Parses per‑item proposal outputs into store rows."},
    {"item": "K209", "why": "Ingests proposal outputs and resets skipped counters."},
    {"item": "K219", "why": "Pure parsers for workflow evidence JSON."},
    {"item": "P44", "why": "Ingests missing store results and recomputes counts."},
    {"item": "P25", "why": "Turns raw transcripts/documents into Gnomon claims."},
    {"item": "P26", "why": "Feeds parsed proposals into the audit pipeline."},
    {"item": "Q93", "why": "Parses workflow evidence for evidence table generation."}
  ],
  "8": [
    {"item": "P25", "why": "Loads the Rust core library for Gnomon operations."},
    {"item": "Q96", "why": "Makes the measuring core installable via shared‑library loader."},
    {"item": "Q89", "why": "Accesses core to locate missing ledger entries."}
  ],
  "9": [],
  "10": [
    {"item": "K135", "why": "Independently checks generated proofs against canonical representation."},
    {"item": "Q92", "why": "Verifies findings by re‑checking proofs without trusting core."},
    {"item": "Q93", "why": "Validates workflow evidence proofs for integrity."},
    {"item": "Q89", "why": "Confirms proof hashes match ledger entries."},
    {"item": "P25", "why": "Provides proof verification for the knowledge store."}
  ],
  "11": [
    {"item": "P42", "why": "Ranks problem kinds using headroom per unit of free compute."},
    {"item": "P22", "why": "Orders queue items by information‑per‑cost metric."}
  ],
  "12": [
    {"item": "Q74", "why": "Canonical JSON ensures stable hashes across field concatenations."},
    {"item": "Q89", "why": "Recomputes SHA‑256 hashes for ledger consistency checks."}
  ]
}
