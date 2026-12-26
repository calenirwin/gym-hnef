# Toffle

[Play on calenirwin.com](https://calenirwin.com/toffle/)

An 11 × 11 Copenhagen Hnefatafl game for a phone or a computer. The raiders
move first. Pick a red fighter and a destination or use + to start with the
guard, pass the board to a second player or create a private invitation.
The book opens the illustrated rules. The speaker switches on water and timber
sounds. The lightbulb shows a legal suggestion. Esc clears the current move.

## Local game

Serve the unchanged public directory. No build, sign-in, external script or
model download is needed. Solo and pass-and-play use local storage. A saved
game is a list of moves, replayed through the rules on load. Audio is opt-in.

    python3 -m http.server 8080 --directory toffle/public

## Tests

Run these from the repository root. The parity test uses the existing Python
package. Browser checks use Playwright for Node and Chromium. Set CHROME to
the path of a local Chromium if it is outside the usual Playwright cache.

    node --test toffle/tests/*.test.mjs
    node toffle/tests/parity.mjs
    node toffle/tests/browser.cjs

The browser suite drives a game through its final move and rematch, exercises
undo, saves, sides, settings and hints, checks 14 viewport sizes and connects
two isolated sessions to the room handler with simulated storage and sockets.

## Rules and players

See [the Copenhagen specification](../docs/copenhagen-rules.md) and
[the published rules](https://aagenielsen.dk/copenhagen_rules.php).
The browser port follows the Python v2 profile. Only a flanking move closes
a shield wall. The third occurrence of the same board and turn loses for the
guard. The fort test recognises permanent walls, including the two published
diagrams. More complex forts can go unrecognised. Local games allow a manual
dead-position draw. Online games have no automated dead-position referee.

Easy uses the existing heuristic-v1 score with random tie breaks. Normal
compares replies. Hard also explores forcing continuations on the highest
ranked lines. Search runs in a dedicated module worker and falls back to the
one-ply player if the worker is unavailable. The strength labels are for
play, without ratings or a claim of trained strength.

The agent boundary is a position plus a list of prior board keys and an
answer of [from, to], using row-major indices 0 to 120. Every answer must
pass legal() before it reaches the board. A future model can implement
this boundary in think.mjs with legal masking and keep the existing UI.
Use independent held-out games on both sides for strength comparisons.
The legacy 5 × 5 weights cannot score this action space.

## Invite service

The isolated toffle-rooms Worker uses rooms.mjs and public/rules.mjs.
It binds TABLE to the SQLite Durable Object class Table (migration v1)
and LIMIT to a rate limiter of 30 connections per minute per IP. Code in
invite.mjs selects the socket host. Keep its origin allowlist in sync with
any future domain. There is no change to the portfolio API or database.

A URL fragment carries one guest invitation. The first guest to use it claims
the remaining seat. Each browser retains its own seat key for reconnection.
A room holds the two keys, position and move list, expires after 24 hours
without play and has no chat or player profiles. Online seats cannot undo
moves or use the built-in hint. The static public directory is also the
portfolio release artifact. Copy it to public/toffle when updating the site.
The previous web table and Python research commands remain available.

DM Sans is distributed under the SIL Open Font License in public/OFL.txt.
