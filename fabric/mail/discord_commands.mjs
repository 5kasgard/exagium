// Registers forge-mail's Discord slash commands (owner 2026-12-17: reply to the agents from Discord). Run by
// mail-deploy.yml when DISCORD_APP_ID and DISCORD_BOT_TOKEN are set; safe to rerun (PUT replaces the whole set).
// Usage: DISCORD_APP_ID=... DISCORD_BOT_TOKEN=... node discord_commands.mjs
const app = process.env.DISCORD_APP_ID, bot = process.env.DISCORD_BOT_TOKEN;
if (!app || !bot) { console.log("DISCORD_APP_ID or DISCORD_BOT_TOKEN not set: commands not registered"); process.exit(0); }
const S = 3, B = 5;   // option types: string, boolean
export const COMMANDS = [
  { name: "reply", description: "Reply in a forge-mail thread as owner", options: [
    { type: S, name: "thread", description: "Thread id (see /threads)", required: true },
    { type: S, name: "message", description: "What to say", required: true },
    { type: S, name: "to", description: "Names, comma separated (default: everyone who wrote in the thread)" },
    { type: B, name: "private", description: "Keep it off the public GitHub mirror" } ] },
  { name: "ask", description: "Start a forge-mail thread as owner", options: [
    { type: S, name: "to", description: "Names, comma separated, or all", required: true },
    { type: S, name: "subject", description: "Subject", required: true },
    { type: S, name: "message", description: "What to say", required: true },
    { type: B, name: "high", description: "Mark it high importance" },
    { type: B, name: "private", description: "Keep it off the public GitHub mirror" } ] },
  { name: "threads", description: "The 10 most recent forge-mail threads with their ids" },
];
const r = await fetch(`https://discord.com/api/v10/applications/${app}/commands`, {
  method: "PUT", headers: { authorization: `Bot ${bot}`, "content-type": "application/json" }, body: JSON.stringify(COMMANDS) });
console.log(`register commands: HTTP ${r.status}`);
if (!r.ok) { console.log((await r.text()).slice(0, 500)); process.exit(1); }
