"""Derivation-aware provenance graph with revocation/invalidation cascade (queue P26d).

Builds a directed provenance graph across:
- facts/register.json (fact:<id> -> cited_by targets & repo references)
- research/cards/*.md (url:<url> -> supports -> claim:<card>#<n> -> supports -> card:<card> -> informs -> targets)
- cross-card citations, shared source URLs, and repo file citations.

Usage:
    python3 -I facts/provenance.py <repo_root> --invalidate <node_id> [--json]
"""
from collections import Counter, deque
import argparse
import json
import os
from pathlib import Path
import re
import sys

URL_RE = re.compile(r"https?://(?:[^\s\])>\"'()]|\([^\s\])>\"'()]*\))+")
ITEM_RE = re.compile(r"\b([PRQK]\d+[a-z]?)\b")
PATH_RE = re.compile(
    r"\b(?:[a-zA-Z0-9_.-]+/)+[a-zA-Z0-9_.-]+\b"
    r"|\b[a-zA-Z0-9_.-]+\.(?:py|yml|yaml|json|md|sh|txt)\b"
)
CARD_LINK_RE = re.compile(r"research/cards/([A-Za-z0-9_-]+)\.md\b")
QUOTE_SPAN_RE = re.compile(r'"[^"]*"|“[^”]*”')
SKIP_DIRS = {".git", "__pycache__", "runs", ".github", "node_modules", ".pytest_cache"}
SCAN_EXTS = (".py", ".md", ".json", ".yml", ".yaml")
REPO_SCAN_EXCLUDE_FILES = {"facts/register.json", "facts/provenance.py"}


def _clean_url(url: str) -> str:
    return url.rstrip(".,;:")


def _strip_urls(text: str) -> str:
    return URL_RE.sub(" ", text)


def _strip_quotes_and_urls(text: str) -> str:
    no_quotes = QUOTE_SPAN_RE.sub(" ", text)
    return URL_RE.sub(" ", no_quotes)


def _node_kind(node_id: str) -> str:
    if ":" in node_id:
        return node_id.split(":", 1)[0]
    return "unknown"


def _resolve_repo_path(candidate: str, root_path: Path) -> str | None:
    p = candidate.strip("./")
    if not p:
        return None
    if (root_path / p).exists():
        return p
    if "/" not in p:
        wf = root_path / ".github" / "workflows" / p
        if wf.is_file():
            return f".github/workflows/{p}"
    return None


def _normalize_cited_by(entry: str, root_path: Path) -> list[str]:
    """Normalize a facts/register.json cited_by string into doc:/item:/target: node IDs."""
    targets: list[str] = []
    for m in PATH_RE.finditer(entry):
        resolved = _resolve_repo_path(m.group(0), root_path)
        if resolved:
            targets.append(f"doc:{resolved}")
    for m in ITEM_RE.finditer(entry):
        targets.append(f"item:{m.group(1)}")
    if not targets:
        cleaned = re.sub(r"\s+", " ", entry).strip()
        if cleaned:
            targets.append(f"target:{cleaned}")
    # Preserve deterministic order without duplicates
    return list(dict.fromkeys(targets))


def _parse_informs_targets(text: str, known_cards: set[str]) -> list[str]:
    """Parse targets from an explicit Informs:/Targets: metadata line."""
    targets: list[str] = []
    for raw in re.split(r"[,;]+", text):
        tok = raw.strip()
        if not tok:
            continue
        if tok.startswith(("item:", "doc:", "card:", "fact:", "claim:", "url:", "target:")):
            targets.append(tok)
            continue
        m_card_path = CARD_LINK_RE.search(tok)
        if m_card_path:
            targets.append(f"card:{m_card_path.group(1)}")
            continue
        if tok in known_cards:
            targets.append(f"card:{tok}")
            continue
        if PATH_RE.fullmatch(tok):
            targets.append(f"doc:{tok.strip('./')}")
            continue
        if ITEM_RE.fullmatch(tok):
            targets.append(f"item:{tok}")
            continue
        for m in PATH_RE.finditer(tok):
            targets.append(f"doc:{m.group(0).strip('./')}")
        for m in ITEM_RE.finditer(tok):
            targets.append(f"item:{m.group(1)}")
    return list(dict.fromkeys(targets))


class ProvenanceGraph:
    """Directed derivation-aware provenance graph."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}
        self.edges: dict[str, dict[str, str]] = {}

    def add_node(self, node_id: str, **attrs) -> None:
        info = self.nodes.setdefault(node_id, {"kind": _node_kind(node_id)})
        info.update(attrs)

    def add_edge(self, src: str, dst: str, relation: str = "depends") -> None:
        if src == dst:
            return
        self.add_node(src)
        self.add_node(dst)
        self.edges.setdefault(src, {})
        if dst not in self.edges[src]:
            self.edges[src][dst] = relation

    def summary(self) -> dict:
        counts = Counter(info.get("kind", "unknown") for info in self.nodes.values())
        edge_count = sum(len(nbrs) for nbrs in self.edges.values())
        return {
            "nodes": len(self.nodes),
            "edges": edge_count,
            "facts": counts.get("fact", 0),
            "cards": counts.get("card", 0),
            "claims": counts.get("claim", 0),
            "urls": counts.get("url", 0),
            "docs": counts.get("doc", 0),
            "items": counts.get("item", 0),
            "targets": counts.get("target", 0),
        }

    def invalidate_cascade(self, seed_ids) -> dict:
        """Propagate revocation/staleness downstream from seed_ids via BFS.

        Cycle-safe. Returns deterministic sorted affected dependant IDs (excluding
        seeds) and shortest derivation paths explaining why each was flagged.
        """
        if isinstance(seed_ids, str):
            seeds = [seed_ids]
        else:
            seeds = list(seed_ids)

        visited: set[str] = set(seeds)
        queue: deque[tuple[str, list[str]]] = deque()
        paths: dict[str, list[str]] = {}

        for s in seeds:
            queue.append((s, [s]))

        while queue:
            curr, curr_path = queue.popleft()
            for nxt in sorted(self.edges.get(curr, {})):
                if nxt not in visited:
                    visited.add(nxt)
                    nxt_path = curr_path + [nxt]
                    paths[nxt] = nxt_path
                    queue.append((nxt, nxt_path))

        affected = sorted(paths.keys())
        return {
            "seeds": seeds,
            "affected": affected,
            "paths": {k: paths[k] for k in affected},
        }

    @classmethod
    def from_repo(cls, root: str | os.PathLike, scan_repo: bool = True) -> "ProvenanceGraph":
        root_path = Path(root).resolve()
        graph = cls()

        # 1. Load facts/register.json
        reg_path = root_path / "facts" / "register.json"
        fact_ids: list[str] = []
        fact_urls: dict[str, list[str]] = {}
        if reg_path.is_file():
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            for f in reg.get("facts", []):
                fid = f["id"]
                fact_ids.append(fid)
                fnode = f"fact:{fid}"
                graph.add_node(fnode, kind="fact", id=fid)
                probe = f.get("probe") or {}
                if probe.get("url"):
                    u = _clean_url(probe["url"])
                    unode = f"url:{u}"
                    graph.add_edge(unode, fnode, "supports")
                    fact_urls.setdefault(u, []).append(fnode)
                for entry in f.get("cited_by") or []:
                    for target in _normalize_cited_by(entry, root_path):
                        graph.add_edge(fnode, target, "cited_by")

        # 2. Load research/cards/*.md
        cards_dir = root_path / "research" / "cards"
        card_files = sorted(cards_dir.glob("*.md")) if cards_dir.is_dir() else []
        known_cards = {p.stem for p in card_files}
        url_to_claims: dict[str, list[tuple[str, str]]] = {}

        fact_id_set = set(fact_ids)
        fact_combined = (
            re.compile(r"(?:fact:|\b)(" + "|".join(re.escape(fid) for fid in sorted(fact_ids, key=len, reverse=True)) + r")\b")
            if fact_ids
            else None
        )
        card_combined = (
            re.compile(
                r"(?:research/cards/|card:|(?:\b(?:card|cites|builds on|depends on|see)\s+))("
                + "|".join(re.escape(cid) for cid in sorted(known_cards, key=len, reverse=True))
                + r")(?:\.md)?\b",
                re.IGNORECASE,
            )
            if known_cards
            else None
        )

        for card_path in card_files:
            card_id = card_path.stem
            cnode = f"card:{card_id}"
            graph.add_node(cnode, kind="card", id=card_id, path=f"research/cards/{card_path.name}")

            text = card_path.read_text(encoding="utf-8", errors="replace")
            section = ""
            claim_idx = 0
            body_lines: list[str] = []

            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("## "):
                    section = stripped[3:].strip().lower()
                    continue
                if stripped.startswith("# ") or stripped.startswith("Made by the queue worker") or stripped.startswith(">"):
                    continue

                # Explicit Informs: / Targets: metadata lines
                m_informs = re.match(r"^(?:Informs|Targets)\s*:\s*(.+)$", stripped, re.IGNORECASE)
                if m_informs:
                    for target in _parse_informs_targets(m_informs.group(1), known_cards):
                        graph.add_edge(cnode, target, "informs")
                    continue

                body_lines.append(line)

                if not section.startswith("open questions") and stripped.startswith("- **"):
                    claim_idx += 1
                    clnode = f"claim:{card_id}#{claim_idx}"
                    graph.add_node(clnode, kind="claim", card=card_id, index=claim_idx)
                    graph.add_edge(clnode, cnode, "supports")

                    for raw_url in URL_RE.findall(line):
                        u = _clean_url(raw_url)
                        unode = f"url:{u}"
                        graph.add_edge(unode, clnode, "supports")
                        url_to_claims.setdefault(u, []).append((clnode, card_id))

            clean_body = _strip_quotes_and_urls("\n".join(body_lines))
            # Cross-card citations in card body (outside quotes & URLs)
            if card_combined is not None:
                for other_cid in set(card_combined.findall(clean_body)):
                    if other_cid != card_id and other_cid in known_cards:
                        graph.add_edge(f"card:{other_cid}", cnode, "informs")
            # Fact citations in card body (outside quotes & URLs)
            if fact_combined is not None:
                for fid in set(fact_combined.findall(clean_body)):
                    if fid in fact_id_set:
                        graph.add_edge(f"fact:{fid}", cnode, "cited_by_card")

        # 3. Cross-claim edges for shared source URLs (across different cards)
        for u, claim_entries in url_to_claims.items():
            for clnode, card_id in claim_entries:
                for fnode in fact_urls.get(u, []):
                    graph.add_edge(fnode, clnode, "same_source")
            if len(claim_entries) > 1:
                for cl_a, card_a in claim_entries:
                    for cl_b, card_b in claim_entries:
                        if card_a != card_b:
                            graph.add_edge(cl_a, cl_b, "shares_url")

        # 4. Optional repo scan for references to research/cards/<id>.md or fact:<id>
        if scan_repo:
            for dirpath, dirnames, filenames in os.walk(root_path):
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
                for fn in sorted(filenames):
                    if not fn.endswith(SCAN_EXTS):
                        continue
                    if fn.startswith("test_") or fn.endswith("_test.py"):
                        continue
                    full_path = Path(dirpath) / fn
                    rel = full_path.relative_to(root_path).as_posix()
                    if rel in REPO_SCAN_EXCLUDE_FILES or rel.startswith("research/cards/"):
                        continue
                    try:
                        content = full_path.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        continue
                    dnode = f"doc:{rel}"
                    for m in CARD_LINK_RE.finditer(content):
                        cid = m.group(1)
                        if cid in known_cards:
                            graph.add_edge(f"card:{cid}", dnode, "informs")
                    if fact_combined is not None:
                        content_no_urls = _strip_urls(content)
                        for fid in set(fact_combined.findall(content_no_urls)):
                            if fid in fact_id_set:
                                graph.add_edge(f"fact:{fid}", dnode, "cited_in")

        return graph


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build provenance graph and compute invalidation cascade."
    )
    parser.add_argument("root", help="Repository root directory")
    parser.add_argument(
        "--invalidate",
        action="append",
        required=True,
        dest="seeds",
        help="Seed node ID to invalidate (e.g. fact:uci-tls, claim:R1#1, card:R1, url:...)",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args(argv)

    graph = ProvenanceGraph.from_repo(args.root)
    res = graph.invalidate_cascade(args.seeds)

    if args.json:
        print(json.dumps({"summary": graph.summary(), **res}, indent=2))
    else:
        s = graph.summary()
        print(
            f"Graph: {s['nodes']} nodes ({s['facts']} facts, {s['cards']} cards, "
            f"{s['claims']} claims, {s['urls']} urls), {s['edges']} edges"
        )
        print(f"Seeds: {', '.join(res['seeds'])}")
        print(f"Affected dependants ({len(res['affected'])}):")
        for dep in res["affected"]:
            chain = " -> ".join(res["paths"][dep])
            print(f"  - {dep}  [{chain}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
