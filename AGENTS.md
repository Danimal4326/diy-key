# diy-key: agent rules

The project rules, protocol facts, layout and test command are in
[CLAUDE.md](CLAUDE.md). The global Hutch rules in
`~/.config/opencode/AGENTS.md` still apply.

Read `CLAUDE.md` and `docs/reference/spec.md` before changing protocol code, and run
`PYTHONDONTWRITEBYTECODE=1 venv/bin/python -m unittest discover -s diykey/tests -t .` before declaring work
done.
