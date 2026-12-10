# Engineering Conventions

Shared conventions first; the repo's own map, invariants, and gotchas follow below (CLAUDE.md stays a thin pointer here).
When this file and an enforcing hook disagree, the hook wins — fix whichever is wrong in the same commit.

## First principles

1. Code self-describes through naming and structure; a comment or docstring earns its place only when it adds what the code cannot say — the why, a non-obvious constraint — and then it is one line, dense, and evergreen.
   Never narrate what the code does, the change you made, or its correctness; a comment that restates the code means delete the comment or rename the code.
2. Never use emojis in generated code.
3. Do not generate markdown files unless instructed to do so.
4. Prose in Markdown is one sentence per line — never hard-wrap.
   Single newlines render as spaces, so this is invisible to readers while keeping diffs and blame line-precise.
   (Tables, code blocks, and list items stay one line each.)

## The gate

- `make check` is the gate: lint + format check + typecheck + tests. The pre-commit hook runs it and remembers the tree that passed, so the same gate is never paid for twice.
- `make fmt` auto-fixes what the gate would flag.
- `make dev` once on a fresh clone: installs dependencies and wires the git hooks; dormant until then.
- The pre-commit hook runs the secret scan and the gate, cached by tree hash; CI still runs the gate.
  `SKIP_GATE=1 git commit` skips the gate alone, for a commit whose one failing case was fixed and re-run on its own; never `--no-verify`, which drops the secret scan and the message check too.
  A `Makefile` that defines `check-staged` gets that instead: nothing for a commit that stages nothing a check reads, and otherwise lint and types in full, and only the tests the staged change reaches.
- The gate is incremental: every tool whose cache cannot pass a failing check caches (eslint, tsc, cspell); Prettier runs uncached because its cache has cleared unformatted files that a cold CI then rejected. A warm no-change gate should cost seconds; treat a slow warm gate as a defect.
- Where CI exists, it runs exactly `make check` — local and CI cannot drift.

## Tests

- Load the `testing` skill before choosing, writing, changing or running tests; it owns the admission bar and the cost rules.
- A change starts from zero new tests and keeps one only for a named consequential mistake no existing test catches, its expected value taken from the contract, never from the code or a stub.
- No vacuous tests: no echo of a constant, a stub's response or the implementation, no test of a library alone, no assertion that cannot fail; a missing test beats one of these.
- Each test lives in a module whose suffix names its layer and opens with `Input: ... Output: ...` and a `Catches:` line naming the mistake it catches.
- Run the smallest set a change reaches: one file while iterating, then the commit, whose hook runs the staged change's tests; the whole gate is CI's, or one run before landing where there is no CI; never rerun a passing gate on an unchanged tree.
- Every test stays within one second measured cold (`make budget`); whole-suite and matrix runs live in `_sweep` modules, outside the gate.

## Commit messages

- Format: `<type>(<scope>): Sentence case ending with period.` — subject only, no trailers.
  Some repos drop the scope; `.githooks/commit-msg` is the source of truth for exact types and scopes.
- Base types: feat, fix, docs, chore, clean, revert. Repos may extend.
- Backtick code identifiers and filenames in the subject.
- One logical change per commit (one fix, one feature, one phase); a snapshot or doc truth-keeping edit rides the commit that caused it.
- For a bug fix, land the failing test with the fix.
- Commit locally and stop: nothing is pushed before the operator reviews it, unless they say otherwise in the session.
- Parallel work lands on the default branch by rebase and fast-forward, never a merge commit.

# constellation

## First Principles

1. Avoid `__init__.py` files - use direct imports instead.

## Utilities

Aggregate targets from the root: `make check|lint|test|typecheck` run over all packages.
