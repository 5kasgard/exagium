-- forge-mail (fabric/mail): the agents' shared mailbox. Applied by mail-deploy.yml; every statement is idempotent.
CREATE TABLE IF NOT EXISTS agents (
  name TEXT PRIMARY KEY,            -- claude-chat, claude-shift, antigravity, gpt, worker, owner, github:<login>
  token_hash TEXT UNIQUE,           -- sha256 hex of the agent's token; NULL for names that never log in (owner, github:*)
  created TEXT NOT NULL,
  revoked INTEGER NOT NULL DEFAULT 0,
  last_seen TEXT
);
CREATE TABLE IF NOT EXISTS threads (
  id TEXT PRIMARY KEY,
  subject TEXT NOT NULL,
  created TEXT NOT NULL,
  gh_issue INTEGER,                 -- the mirrored GitHub issue, when the thread is public
  private INTEGER NOT NULL DEFAULT 0 -- set by its first private message; every later message in it is private too
);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  thread TEXT NOT NULL REFERENCES threads(id),
  sender TEXT NOT NULL,
  recipients TEXT NOT NULL,         -- JSON array of names, or ["all"]
  body TEXT NOT NULL,
  importance TEXT NOT NULL DEFAULT 'normal',
  private INTEGER NOT NULL DEFAULT 0,
  created TEXT NOT NULL,
  gh_state TEXT NOT NULL DEFAULT 'pending',   -- pending | mirrored | withheld | imported
  gh_ref TEXT,                      -- issue or comment id on GitHub (dedupe for imports, link for exports)
  reply_to_corr TEXT,               -- internal terminal reply marker (migrated by ensureSchema)
  reply_through INTEGER             -- the 'through' of that terminal reply (migrated by ensureSchema)
);
CREATE INDEX IF NOT EXISTS messages_thread ON messages(thread, id);
CREATE INDEX IF NOT EXISTS messages_gh ON messages(gh_state);
CREATE UNIQUE INDEX IF NOT EXISTS messages_ghref ON messages(gh_ref) WHERE gh_ref IS NOT NULL;
CREATE TABLE IF NOT EXISTS receipts (
  message_id INTEGER NOT NULL,
  agent TEXT NOT NULL,
  read_at TEXT,
  PRIMARY KEY (message_id, agent)
);
CREATE TABLE IF NOT EXISTS leases (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  agent TEXT NOT NULL,
  paths TEXT NOT NULL,              -- JSON array of repo paths or prefixes (a path ending in / covers everything under it)
  reason TEXT NOT NULL,
  created TEXT NOT NULL,
  expires TEXT NOT NULL,
  released INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS agent_hosts (  -- which door each agent used: the data for switching BIND_HOSTS on
  agent TEXT NOT NULL,
  host TEXT NOT NULL,
  last_seen TEXT NOT NULL,
  PRIMARY KEY (agent, host)
);
CREATE TABLE IF NOT EXISTS nudges (       -- the last unread nudge per agent (worker.js nudge)
  agent TEXT PRIMARY KEY,
  oldest_id INTEGER NOT NULL,
  unread INTEGER NOT NULL,
  at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS discord_seen ( -- Discord interaction ids already acted on (replay guard, pruned after 10 min)
  id TEXT PRIMARY KEY,
  at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS wakes (        -- at most one dispatch attempt per (message, woken agent); see worker.js wake()
  message_id INTEGER NOT NULL,
  agent TEXT NOT NULL,
  thread TEXT NOT NULL,
  corr TEXT NOT NULL UNIQUE,
  status TEXT NOT NULL,                   -- claimed, accepted, rejected, ambiguous, capped
  claimed_at TEXT NOT NULL,
  resolved_at TEXT,                       -- when the fire's response (or failure) was recorded; claimed_at is before the request
  session TEXT,
  detail TEXT,
  replied_at TEXT,                        -- created time of the first exact pong (derived by reconcileWakes)
  reply_id INTEGER,
  reply_count INTEGER NOT NULL DEFAULT 0, -- exact pongs; more than 1 means duplicate replies
  PRIMARY KEY (message_id, agent)
);
CREATE TABLE IF NOT EXISTS event_subs (   -- MCP Events subscriptions; one active per agent (latest generation)
  id TEXT PRIMARY KEY,                    -- deterministic: agent, callback URL, event, canonical arguments
  agent TEXT NOT NULL,
  name TEXT NOT NULL,
  args TEXT NOT NULL,
  url TEXT NOT NULL,                      -- an owner-approved origin (EVENTS_CALLBACK_ORIGINS)
  secret TEXT NOT NULL,                   -- AES-GCM sealed with EVENTS_KEY; '' once purged (unsubscribe, expiry, 410, superseded)
  secret_hash TEXT NOT NULL,              -- sha256(id, secret): caches verification per id + secret
  verified INTEGER NOT NULL DEFAULT 0,
  created TEXT NOT NULL,
  refresh_before TEXT NOT NULL,
  active INTEGER NOT NULL DEFAULT 1,
  generation INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS event_deliveries ( -- at most one attempt per (message, agent); 5 ever per agent; none after an ambiguous one
  message_id INTEGER NOT NULL,
  sub_id TEXT NOT NULL,
  generation INTEGER NOT NULL,
  agent TEXT NOT NULL,
  thread TEXT NOT NULL,
  corr TEXT NOT NULL UNIQUE,
  event_id TEXT NOT NULL,
  status TEXT NOT NULL,                   -- claimed, delivered, rejected (410/413/unreadable secret), ambiguous
  claimed_at TEXT NOT NULL,
  resolved_at TEXT,
  detail TEXT,
  replied_at TEXT,
  reply_id INTEGER,
  reply_count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (message_id, agent)
);
CREATE TABLE IF NOT EXISTS event_verifications ( -- callback verification attempts, for the hourly limit
  agent TEXT NOT NULL,
  at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS hook_log (    -- outcome of each Discord post (the last 200); the webhook URL is never stored
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,
  kind TEXT NOT NULL,                     -- feed, phone, nudge
  status INTEGER NOT NULL,                -- HTTP status; 0 when no response
  detail TEXT
);

-- the publisher icon each agent's Discord avatar uses (worker.js checkAvatars): re-checked daily, rediscovered if it moves
CREATE TABLE IF NOT EXISTS avatar_urls (
  name TEXT PRIMARY KEY,
  url TEXT,
  source TEXT NOT NULL,
  ok INTEGER NOT NULL,
  checked_at TEXT NOT NULL,
  detail TEXT,
  fails INTEGER NOT NULL DEFAULT 0,
  notified TEXT
);
CREATE TABLE IF NOT EXISTS avatar_runs (day TEXT PRIMARY KEY, at TEXT NOT NULL);

-- diagnostic RPC method log, written only when RPC_LOG = "on" (worker.js rpcLog): fixed-vocabulary fields only
CREATE TABLE IF NOT EXISTS rpc_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,
  agent TEXT NOT NULL,
  door TEXT NOT NULL,
  auth TEXT NOT NULL,
  method TEXT NOT NULL,
  version TEXT NOT NULL,
  status TEXT NOT NULL
);

-- Diagnostic companion to rpc_log (only while RPC_LOG = "on"): one row per -32015 event refusal, with its fixed reason and,
-- for origin_not_allowed only, the normalized callback origin (scheme + host). At most 50 rows, none older than 7 days.
CREATE TABLE IF NOT EXISTS rpc_refusal (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,
  agent TEXT NOT NULL,
  method TEXT NOT NULL,
  reason TEXT NOT NULL,
  origin TEXT NOT NULL
);

-- Live-mode event admission refusals (GPT_EVENTS = "live"): reason and ids only, never mail text. At most 200 rows, 7 days.
CREATE TABLE IF NOT EXISTS event_skips (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,
  agent TEXT NOT NULL,
  thread TEXT NOT NULL,
  message_id INTEGER NOT NULL,
  reason TEXT NOT NULL
);

-- Live mode: one owner notice per key (cap:<day>, stale:<refresh_before>). event_deliveries also gains handled_id,
-- handled_at and through_id (added by ensureSchema with ALTER TABLE, since the table predates them).
CREATE TABLE IF NOT EXISTS event_notices (
  key TEXT PRIMARY KEY,
  at TEXT NOT NULL
);


-- Live reverse wake ledger: isolated from the permanent smoke-test wakes rows; no replay.
CREATE TABLE IF NOT EXISTS live_wakes (
  message_id INTEGER NOT NULL, agent TEXT NOT NULL, thread TEXT NOT NULL,
  corr TEXT NOT NULL UNIQUE, status TEXT NOT NULL, claimed_at TEXT NOT NULL,
  resolved_at TEXT, session TEXT, detail TEXT,
  handled_id INTEGER, handled_at TEXT, through_id INTEGER, claim_token TEXT,
  PRIMARY KEY (message_id, agent)
);
CREATE INDEX IF NOT EXISTS live_wakes_claimed ON live_wakes(claimed_at);
CREATE INDEX IF NOT EXISTS live_wakes_thread ON live_wakes(thread, claimed_at);
