"""Deliberately break the reverse live guards in isolated, network-free test copies.
Run: python3 fabric/mail/test_reverse_mutants.py (requires Node 22+ with node:sqlite).
No repository source, remote service or live configuration is changed.
"""
from pathlib import Path
import tempfile, subprocess, concurrent.futures, shutil
root=Path(__file__).resolve().parent; base=(root/'worker.js').read_text()
mutants={
 "marker": ('hold ? "withheld" : "pending", replyToCorr, replyToCorr ? replyThrough','hold ? "withheld" : "pending", null, replyToCorr ? replyThrough'),
 "claim-race": ('AND handled_id IS NULL RETURNING message_id','RETURNING message_id'),
 "turn": ("${ROUND_START}), 0)) < ?6","${ROUND_START}), 0)) >= 0 AND ?6 >= 0"),
 # the round reset (owner 2026-12-26): each mutant must be caught by test_mail.mjs
 "thread-daily-bad-value-off": ('n <= 1000 ? n : 1; };', 'n <= 1000 ? n : 0; };'),
 "round-github-blocks": ("AND rp.sender != messages.sender AND rp.sender NOT LIKE 'github:%'\n", 'AND rp.sender != messages.sender\n'),
 "thread-wakes-subject-exempt": ('WHERE tw.thread = ${t}\n      AND tw.claimed_at', "WHERE tw.thread = ${t} AND tw.thread NOT IN (SELECT id FROM threads WHERE subject LIKE '[event-test] %')\n      AND tw.claimed_at"),
 "rev-pending-subject-exempt": ('AND NOT EXISTS (SELECT 1 FROM event_deliveries d WHERE d.thread = ?3\n', "AND NOT EXISTS (SELECT 1 FROM event_deliveries d WHERE d.thread = ?3 AND d.thread NOT IN (SELECT id FROM threads WHERE subject LIKE '[event-test] %')\n"),
 "rev-pending-label-subject-exempt": ('UNION ALL SELECT 1 FROM event_deliveries d WHERE d.thread = ?1\n', "UNION ALL SELECT 1 FROM event_deliveries d WHERE d.thread = ?1 AND d.thread NOT IN (SELECT id FROM threads WHERE subject LIKE '[event-test] %')\n"),
 "purge-keeps-any-test-subject": ("WHERE subject IN ('[event-test] 1', '[event-test] 2', '[event-test] 3', '[event-test] 4', '[event-test] 5'))`)", "WHERE subject LIKE '[event-test] %')`)"),
 "no-backfill": ('    WHERE reply_to_corr IS NOT NULL AND reply_through IS NULL`).run();', '    WHERE 0`).run();'),
 "thread-wakes-counts-not-sent": ("      AND tw.claimed_at > ${s} AND tw.status != 'not_sent')", '      AND tw.claimed_at > ${s})'),
 "thread-wakes-counts-rejected": ("tl.claimed_at > ${s} AND tl.status != 'rejected'))`;", 'tl.claimed_at > ${s}))`;'),
 # the forward guarded INSERT's thread-daily clause is not listed: sequentially the pre-check refuses first (as the turn clause)
 "fwd-thread-daily-precheck": ('    else if (threadDaily && (await env.DB.prepare(`SELECT ${THREAD_WAKES("?1", "?2")} AS n`).bind(msg.thread, dayAgo).first()).n >= threadDaily) reason = "thread_daily";\n', ''),
 "rev-thread-daily-guard": ('AND (?10 = 0 OR ${THREAD_WAKES("?3", "?7")} < ?10)', 'AND (1 OR ${THREAD_WAKES("?3", "?7")} < ?10)'),
 "rev-thread-daily-label": ('bind(msg.thread, since).first()).n >= threadDaily) reason = "thread_daily";', 'bind(msg.thread, since).first()).n >= threadDaily) reason = "claim_refused";'),
 "thread-wakes-one-way": ('+ (SELECT COUNT(*) FROM live_wakes tl WHERE', '+ 0 * (SELECT COUNT(*) FROM live_wakes tl WHERE'),
 "thread-daily-ignored": ('const threadDailyVar = (env) => { const v = env.EVENTS_THREAD_DAILY;', 'const threadDailyVar = (env) => { return 0; const v = env.EVENTS_THREAD_DAILY;'),
 "round-purge-loses-through": ('AND rp.id > COALESCE(messages.reply_through, (SELECT', 'AND rp.id > COALESCE(NULL, (SELECT'),
 "round-ignores-all": ("WHERE value = messages.sender OR value = 'all')", 'WHERE value = messages.sender)'),
 "through-rejects-all": ('includes(me) || JSON.parse(t.recipients).includes("all")) || t.reply_to_corr', 'includes(me)) || t.reply_to_corr'),
 "reply-through-not-stored": ('replyToCorr ? replyThrough : null).first();', 'null).first();'),
 "round-owner-only": ("const ROUND_START = `(sender = 'owner' OR (reply_to_corr IS NOT NULL AND NOT EXISTS", "const ROUND_START = `(sender = 'owner' OR (0 AND NOT EXISTS"),
 "round-any-reply": ("const ROUND_START = `(sender = 'owner' OR (reply_to_corr IS NOT NULL AND NOT EXISTS", "const ROUND_START = `(sender = 'owner' OR (reply_to_corr IS NOT NULL OR NOT EXISTS"),
 "round-through-ignored": ('AND rp.id > COALESCE(messages.reply_through, (SELECT through_id FROM event_deliveries WHERE corr = messages.reply_to_corr),', 'AND rp.id > messages.id + 0 * COALESCE(messages.reply_through, (SELECT through_id FROM event_deliveries WHERE corr = messages.reply_to_corr),'),
 "round-reverse-through-ignored": ('(SELECT through_id FROM live_wakes WHERE corr = messages.reply_to_corr), 0))))`;', '(SELECT NULL FROM live_wakes WHERE corr = messages.reply_to_corr), 0))))`;'),
 "round-owner-blocks": ("AND rp.sender != 'owner' AND rp.sender != messages.sender", 'AND rp.sender != messages.sender'),
 "round-own-blocks": ("AND rp.sender != 'owner' AND rp.sender != messages.sender", "AND rp.sender != 'owner'"),
 "fwd-precheck-owner-only": ('AND id <= ?2 AND ${ROUND_START}), 0)`).bind(msg.thread, msg.id).first()).n;\n  const out = [];', "AND id <= ?2 AND sender = 'owner'), 0)`).bind(msg.thread, msg.id).first()).n;\n  const out = [];"),
 # Not listed: the same count inside deliverLive's guarded INSERT only matters under a concurrent send (the JS check
 # runs first), so a sequential test cannot tell it apart; the round rule there is covered through ROUND_START above.
 "reverse-daily": ("(SELECT COUNT(*) FROM live_wakes WHERE claimed_at > ?7) < ?8","(SELECT COUNT(*) FROM live_wakes WHERE claimed_at > ?7) >= 0 AND ?8 >= 0"),
 "off": ('if (!wakeLiveOn(env) || !wakeConfigured(env) || !list(env.WAKE_SENDERS).includes("gpt"))','if (!wakeConfigured(env) || !list(env.WAKE_SENDERS).includes("gpt"))'),
 "private-admission": ('const blocked = await admissionBlock(env, msg, env.WAKE_PRIVATE);','const blocked = null;'),
 # private-mail admission (Forge Mail #238): each part of the gate must be caught by test_mail.mjs
 "fwd-private-admission": ('let reason = await admissionBlock(env, msg, env.EVENTS_PRIVATE);','let reason = null;'),
 "private-default-on": ('if (!privateIdsOn(optIn)) return "private_excluded";','if (false) return "private_excluded";'),
 "private-loose-optin": ('typeof v === "string" && v === "ids";','String(v).trim().toLowerCase() === "ids";'),
 "private-content": ('if (withheld(body) || withheld(subject) || (await holdsToken(env, body)) || (await holdsToken(env, subject))) return "withheld_content";','if (withheld(body)) return "withheld_content";'),
 "private-wrong-optin": ('const blocked = await admissionBlock(env, msg, env.WAKE_PRIVATE);','const blocked = await admissionBlock(env, msg, env.EVENTS_PRIVATE);'),
 "cron-recovers-private": ('AND ${recoverable(env)}) AND NOT EXISTS','AND 1) AND NOT EXISTS'),
 "held-private-any-age": ("(m.private = 1 AND m.created > '${since}'", "(m.private = 1 AND 1"),
 "held-private-no-history-check": ("        AND NOT EXISTS (SELECT 1 FROM event_deliveries dq WHERE dq.agent = 'gpt' AND dq.message_id = q.id)\n", "        AND 0\n"),
 "held-private-exclusion-counts-as-admitted": ("kp.reason NOT IN ('private_excluded', 'withheld_content'))))`", "1)))`"),
 "held-private-retry-loop": ("      AND m.id > COALESCE((SELECT MAX(dd.message_id) FROM event_deliveries dd WHERE dd.thread = m.thread), 0)\n", ""),
 "held-private-optin-ignored": ("const recoverable = (env) => privateIdsOn(env.EVENTS_PRIVATE)", "const recoverable = (env) => true"),
 "reply-recovers-private": ('      AND ${recoverable(env)}\n      AND EXISTS (SELECT 1 FROM event_skips k','      AND EXISTS (SELECT 1 FROM event_skips k'),
 "recover-withheld-thread": ("AND NOT EXISTS (SELECT 1 FROM messages pw WHERE pw.thread = m.thread AND (pw.private = 1 OR pw.gh_state = 'withheld'))","AND 1"),
 "private-token-check": ('|| (await holdsToken(env, body)) || (await holdsToken(env, subject))) return "withheld_content";','|| false) return "withheld_content";'),
 # Not listed, because they are equivalent once RECOVERABLE_PUBLIC excludes withheld mail (every private message is withheld,
 # and only private messages get private_excluded): dropping "m.private = 0" from RECOVERABLE, and adding
 # 'private_excluded' to eventReply's recovery reasons. The behaviour they would break is covered by the two above.
 "harness-private": ('  if (msg.private || msg.gh_state === "withheld") return [];\n  const test = TEST_SUBJECT','  const test = TEST_SUBJECT'),
 "silent-exclusion": ('if (blocked) { await eventSkip(env, agent, msg, blocked); return','if (blocked) { return'),
 "private-reply": ('private: !!priv || !!anyPriv }, fetchImpl, String(corr)','private: !!priv }, fetchImpl, String(corr)'),
 "legacy-budget": ('(SELECT COUNT(*) FROM live_wakes WHERE claimed_at > ?7) < ?8','(SELECT COUNT(*) FROM wakes WHERE claimed_at > ?7) < ?8'),
 "gpt-pending-blocks-wake": ("AND NOT EXISTS (SELECT 1 FROM event_deliveries d WHERE d.thread = ?3\n","AND NOT EXISTS (SELECT 1 FROM event_deliveries d WHERE 0 AND d.thread = ?3\n"),
 "turn-label": ('      if (run >= turns) reason = "thread_turns";','      if (false) reason = "thread_turns";'),
 "pending-label": ('.bind(msg.thread, pending).first()) reason = "pending";','.bind(msg.thread, pending).first()) reason = "claim_refused";'),
 "purge": ('DELETE FROM live_wakes WHERE claimed_at < ?','DELETE FROM live_wakes WHERE 0 AND claimed_at < ?'),
 "release-without-check": ('AND NOT EXISTS (SELECT 1 FROM messages WHERE reply_to_corr = live_wakes.corr)','AND NOT EXISTS (SELECT 1 FROM messages WHERE 0)'),
 "no-release": ('handled_at = NULL, through_id = NULL\n          WHERE corr = ?','handled_at = NULL, through_id = NULL\n          WHERE 0 AND corr = ?'),
 "recover-holds-for-wake": ("AND NOT EXISTS (SELECT 1 FROM live_wakes w WHERE w.thread = k.thread AND w.claimed_at > ?1","AND NOT EXISTS (SELECT 1 FROM live_wakes w WHERE 0 AND w.thread = k.thread AND w.claimed_at > ?1"),
 "release-keeps-through": ('SET handled_id = NULL, handled_at = NULL, through_id = NULL','SET handled_id = NULL, handled_at = NULL'),
 "reverse-pending-blocks-gpt": ("AND NOT EXISTS (SELECT 1 FROM live_wakes w WHERE w.thread = ?3 AND w.claimed_at > ?9","AND NOT EXISTS (SELECT 1 FROM live_wakes w WHERE 0 AND w.thread = ?3 AND w.claimed_at > ?9"),
}
# The last mutant also blinds the preliminary guard: testing the behavioral guard and not only a redundant layer.
def run(pair):
 name,(a,b)=pair
 assert base.count(a)==1,(name,base.count(a))
 with tempfile.TemporaryDirectory(prefix='mail-mutant-') as td:
  p=Path(td)
  for f in ['test_mail.mjs','schema.sql','wrangler.toml']: shutil.copy(root/f,p/f)
  s=base.replace(a,b)
  if name=='reverse-pending-blocks-gpt':
   s=s.replace('SELECT 1 FROM live_wakes WHERE thread = ? AND claimed_at > ?', 'SELECT 1 FROM live_wakes WHERE 0 AND thread = ? AND claimed_at > ?')
  (p/'worker.js').write_text(s)
  r=subprocess.run(['node','test_mail.mjs'],cwd=p,capture_output=True,text=True,timeout=90)
  out=r.stdout+r.stderr
  if r.returncode and 'AssertionError' in out:
   fail=next((x.strip() for x in out.splitlines() if 'test_mail.mjs:' in x and 'at ' in x),'')
   return name,'KILLED',fail
  return name,('SURVIVED' if not r.returncode else 'INVALID'),out[-400:]
# Four workers is a local test-runner seed (guess), not a service or model limit.
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 results = list(ex.map(run,mutants.items()))
for result in results:
 print(*result,flush=True)
raise SystemExit(0 if all(result[1] == "KILLED" for result in results) else 1)
