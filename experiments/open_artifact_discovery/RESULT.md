# Open artifact discovery: measured proxy, not fitness

Plan fixed in bef7107d4574d6fe54b079b4ba79924b141dd210 before implementation. Source main eb45f2cf23ebdf751602cb569bf03fe2f516897e, pilot queue fdd689548613c2879eae6bd8cf2d43f80b7fccb1 (queue blob 55e379f1dacc7281c49a3f80d6aa91c7428565f9). Connector-materialized all 332 Python source blobs used by the legacy index, verified each against its pinned Git blob SHA, and the full recursive tracked-blob inventory. Queue projection retained every item's ID, title, first 3000 next characters and touches; no status selection. Local replay, no candidate execution or paid API calls. Final code head 58150b8be1262fa9e15e205820d53d5959e18e4a.

Of 1,088 queue items, 744 had existing tracked touches, totaling 1,259 distinct item/path pairs. The existing index parsed 332 modules, of which the splitter preferred 313; pinned inventory has 1,370 blobs, including metadata for unknown forms. At k=8:

| Proxy | Prior splitter | Initial mixed | Final legacy-preferred |
|---|---:|---:|---:|
| Explicit existing touches visible | 994 | 1259 | 1259 |
| Retrieved when explicitly linked | 994 | 1259 | 1259 |
| Retrieved when target paths/basenames masked | 532 | 477 | 531 |

Initial mixed run at first implementation head: 62 items worse, 13 better, 669 equal by count compared with prior. Final default: 1 worse (K349, experiments/workflow_code_refs.py), 0 better, 743 equal by count; identity substitutions are also retained in result.json. Final replay 80.95 s on the connector executor, not a production latency benchmark. The intermediate revision returned the same aggregate counts (80.23 s); final fix separates structured touches from free text to avoid overlapping filenames. The initial mixed observation predates the final provenance and path fixes. The mixed ranker is still selectable, not recommended as universally better.

Independent reviewer checked exact final code head and verified 8 focused tests, including new unknown binary form, no dereferencing of tracked symlink, dirty AST/test provenance, replaced Git object, protected paths observed but not editable, mixed-rank crowding and explicit filename containing whitespace. Tests use mocked splitter ask; no real paid execution. Review found and prompted fixes for ambiguous basenames, dirty/untracked test references, replacement refs and whitespace. Existing test fixture emits ResourceWarning from splitter's preexisting unclosed files.

Limitations: touches are historical associations, not independent relevance labels; explicitly supplied paths make the first retrieval measure largely an addressability check. Masking names does not remove all semantic clues. No task outcome, prompt-token cost, independent relevance, ability synthesis, new semantic parser, or production speed improvement established. Untracked artifacts, submodule contents, remote media and external environments are outside this particular inventory. Projection/ranker callbacks are trusted caller-supplied functions, not yet a capability that native learning can safely generate and promote. No edit whitelist, guard, runner, spend or merge authority changed.

Replay with branch's script against a checkout of the pinned main and the pinned pilot queue: python experiments/open_artifact_discovery/replay.py --repo PATH --queue-ref fdd689548613c2879eae6bd8cf2d43f80b7fccb1 --out replay.json. A verified materialization may instead be supplied via --queue-file and --inventory; this is how the measured run was performed. Use --mixed to compare the current alternative ranker. The older mixed run is recorded, not substituted for a final-head mixed replay.
