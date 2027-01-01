<!-- nvidia nvidia/nemotron-3-ultra-550b-a55b status=200 latency=103.07s -->

VERDICT FIX-FIRST
1. fabric/mail/worker.js:330-340 — Race condition in event delivery budget: the `INSERT ... SELECT WHERE (SELECT COUNT(*) FROM event_deliveries WHERE agent = ?) < 5` check is not atomic across concurrent requests. Multiple simultaneous messages for the same agent can each observe a count < 5 and all insert, violating the "at most 5 deliveries ever per agent" guarantee.
2. fabric/mail/test_mail.mjs:530-560 — The "at most 5 ever" test only exercises sequential sends (`h = chatgpt(e, { deliver: code })` in a loop), so it does not detect the concurrency bug above.
3. fabric/mail/worker.js:200-210 — `callbackUrl` validation rejects hostnames without a dot (`!h.includes(".")`), but does not block all private/internal domains (e.g., `localhost.localdomain` passes), leaving a potential SSRF vector if DNS rebinding occurs after subscription.
4. fabric/mail/worker.js:370-380 — `reconcileEvents` updates `reply_count` by recounting candidates, but if a new matching pong arrives between the SELECT and the UPDATE, that pong is missed until the next cron run; the cron runs every 30 minutes so the window is large.
5. fabric/mail/schema.sql:85 — `event_deliveries.corr` has a `UNIQUE` constraint but is generated as `e${msg.id}-${hex(6)}` (12 random hex chars). A collision would cause `ON CONFLICT DO NOTHING` to silently drop a delivery attempt without logging or retry.
