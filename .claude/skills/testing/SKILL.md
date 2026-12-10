---
name: testing
description: Test selection, cost and coverage policy. Load before choosing, writing, changing, removing, reviewing or running tests, including delegated test work, and before deciding whether a change needs a test at all.
---

# Testing

Load this before deciding whether to add a test, not alongside the change that writes one.
Every test runs on every commit for the life of the repo, so the suite's cost grows with each one admitted; the policy keeps that growth tied to protection.

## The admission bar

A permanent test has a recurring cost: collection and imports, fixtures, execution, maintenance and flaky failures.
Start from zero new tests and the coverage that already exists; verifying a change and keeping a test are different decisions.
Keep a new test, an added assertion or a parameter row only when all of these hold:

1. It names the caller's contract, a plausible mistake, and the consequence of that mistake; wrong money, lost or corrupted data, broken permissions and broken recovery come first.
2. Its expected value is derived from that contract, independently of the implementation and of any stub's configured response.
3. No existing test already catches the mistake; extend an existing test before adding another, and never cover one mistake once per layer or helper.
4. It runs at the cheapest boundary that faithfully detects the mistake, on the smallest input that proves it.
5. Its unique protection is worth its recurring cost, counting imports and fixtures as well as its body.

If any criterion is missing, do not add the test.
Coverage percentage, test count, a new helper or module, and filling every branch are not reasons.
No new tests is a valid outcome: renames, moves, dead-code removal and refactors rest on existing coverage plus scoped verification.
Temporary probes may verify a change; delete them before it lands and report what they exercised.
State consequential behavior left unverified rather than covering it with a weak test.

For a bug fix, the regression test fails without the fix and passes with it; that shows sensitivity, not permission to keep a test that fails the bar.
One-time migrations, backfills and repair scripts get a dry run and checks after the run, never permanent tests; reusable behavior they change is tested on its own.

## One case per outcome

For each contract keep one representative case per observable outcome: a result, a state change or a side effect.
Different inputs, providers, flags or code paths alone do not justify more rows, and moving a duplicate into a loop or a lower layer does not make it useful.
A matrix over every entry of a table, registry or catalog checks data, not a contract: keep the smallest entry per outcome in the gate and the rest in a `_sweep` module.

## Vacuous tests

A vacuous test has no independent oracle: its expected value is a copy of the implementation, of a stub the test configured, or of a constant.
It fails only when someone edits the code it restates, so it costs maintenance and catches nothing.
Do not write these, and delete them on sight:

- Constant and configuration echoes: an enum, label map, route, option list, column definition or default asserted equal to the literals in the source.
- One-expression restatements: a function whose body is a single expression with no branching worth specifying, tested by repeating that expression.
- Lookup-table restatements: input and output pairs copied from a static map, match or membership set.
- Stub echoes: a collaborator stubbed to return a value, then the unit asserted to return it or to have called the stub with the test's own arguments, with no logic of the unit in between.
- Self-derived expectations: the expected value computed by calling the code under test or by copying its algorithm.
- Third-party behavior: a test that only exercises a library, framework, generated client, serializer or schema declaration.
- Assertions that cannot fail: an import exists, a fresh literal is not empty, a non-nullable return is not null, code with no raising path does not raise.
- Source inspection: searching code or its syntax tree for names, imports, log lines or the absence of deleted code.
- Wording: exact prose, copy or prompt text, unless the text itself is the contract (a figure, an identifier, a validation error).

Keep tests whose expected values come from the contract: precedence in branching, parsing, arithmetic, sorting, filtering, grouping, date and period math, state transitions, and the boundary and null cases of non-trivial logic.
A short function still earns a test when a plausible wrong implementation would pass review and fail the test.
A missing test beats a vacuous one; review each assertion on its own, since a useful test can still carry an echo worth deleting.

## Cost

Test runtime is a review criterion, held per test and for the gate as a whole.

- Every test's setup and call stay within one second measured cold (`make budget`); a test over it is made cheaper or removed before it lands.
- Where the gate runs tests in parallel, a test shares nothing with another: no fixed port, no fixed name, no file outside its own temporary directory.
- Build the smallest world that proves the contract; never a whole product to check one field.
- For batching, pagination and overflow, lower the threshold in the test rather than processing a full-size input, unless the real limit is the contract.
- Test a shared validation rule once, at the boundary that owns it, not once per caller.
- Cross a process, network or app boundary only where that boundary is the contract, and share expensive fixtures where isolation permits.
- Splitting a long loop into many tests is not an optimization when repeated fixtures make the suite slower.
- Never wait through real retries, backoff, polling or rate-limit windows: inject the delay or advance a fake clock, and assert attempts, order and stopping.
- Never assert elapsed wall-clock time; verify timeouts through a deterministic outcome.
- Every run prints its serial test time; a change that grows it noticeably says why, and a change that adds tests removes the ones they make redundant.
- Whole-suite runs, long inputs and data matrices live in `_sweep` modules, out of the gate and run before a release or nightly; each leaves one gate test of its contract at the smallest size.

## Running the minimal set

Run the smallest set of tests a change can affect, and widen only when the change escapes what the selector can see.

- Per commit, the pre-commit hook runs `make check-staged`: nothing for a commit that stages nothing a check reads, and otherwise lint and types in full, and only the tests the staged change reaches; a change to a shared input (manifest, lockfile, test config, the fixtures every test loads) runs them all.
- While iterating, run the one test file you are changing, not the suite.
- Run the whole gate once before a branch lands, on a tree brought up to date with its base; CI runs it in full regardless.
- Never rerun a passing gate on an unchanged tree, and never rerun a comparison right after re-recording what it compares against, since it can only pass.
- A test that depends on a file without importing it is invisible to import-based selection: name the file in the test, or the selector will miss it.
- When several agents share a machine, give each a share of the cores rather than letting every run take all of them.

## Layers and the opening string

A test module's suffix names its layer, and the plugin in `tests/testing_policy.py` marks its tests and refuses one in a module with no layer:

| Suffix | Layer | Runs in the gate |
| --- | --- | --- |
| `_unit` | Logic alone: no database, app or I/O. | Yes |
| `_integration` | A real I/O boundary, such as a database or the filesystem. | Yes |
| `_feature` | The whole app through its public boundary. | Yes |
| `_sweep` | Whole suites, long inputs, data matrices. | No; `-m sweep` |
| `_live` | Billable or external services. | No; `-m live` |

Choose the cheapest layer that still exposes the defect: an integration test needs a real I/O reason, a feature test a distinct failure at the public boundary.
Never stub away the boundary responsible for the defect; when that boundary cannot run, report the blocker and the behavior left uncovered.

Every test opens with a string naming its input, its expected output and the mistake it catches, which is the admission bar written down where review can see it:

```python
def test_rejects_a_period_that_ends_before_it_starts():
    """Input: a period from March 31 to March 1. Output: a validation error.
    Catches: a range check that compares the dates as strings."""
```

A repo adopting the plugin lists its existing modules in `BACKFILL`; the plugin fails when a listed module comes clean, so the list only shrinks.

## Stubs, imports and failing tests

Stub external transports, clocks and randomness, but keep the repo's own decision real.
Patch the narrowest collaborator through its imported module object, never whole modules, package roots or `sys.modules`; a test that needs whole-module fakes or many stubbed collaborators is at the wrong boundary.
When a test fails, decide first whether the product or the test's boundary is wrong; fix a brittle fake or fixture rather than restructuring production code to suit it.
Tests are order-independent and so is the code: a test that fails only in the full run is a bug in shared state, fixed rather than rerun.
Do not change production behavior to satisfy a flaky test; repair the harness, or delete the test and name the protection lost.

## Changing, removing and admitting tests

A test deleted as duplicate coverage names the retained test that catches the same mistake; a passing suite is not evidence of equivalence.
Do not replace a behavioral regression test with a flag check, a stub-call assertion or an assumption about what a library guarantees.
Reassess a moved test rather than copying its assertions; do not delete meaningful financial, isolation, state-transition or recovery coverage merely because it uses stubs.

A review of a change applies this policy to every addition: new tests, added assertions and new parameter rows.
For each, name the consequential defect it detects that existing tests miss, and check its expectation is independent of the code and of any stub.
Withhold approval for an unjustified addition even when the gate passes, pointing at the specific assertion or row; prefer removal or scoped verification, and ask for more tests only for a distinct consequential gap.
