# Security

Alice V2 is experimental research software. Security fixes are reviewed against
the current `main` branch; there is no promise of long-term support for earlier
revisions.

To report a vulnerability, check the repository's **Security** tab for a private
vulnerability reporting option. Use it if available. If that option is absent,
open a public issue asking the repository owner for a private reporting channel,
without including the vulnerability details, exploit, credentials, or private
material. Do not post sensitive details until a private channel is established.

For ordinary bugs, use the issue templates and a minimal artificial example.
Remove personal paths, credentials, and private inputs from diagnostic output.

Checkpoint loading is a trust boundary. Load only artifacts you created or
obtained from a trusted source. The checkpoint helpers use restricted Torch loading; this does not make
untrusted tensor files safe from malformed inputs or excessive allocations. Memory grants and in-process access
checks are research interfaces, not a substitute for authentication and process
isolation in a deployed service.
