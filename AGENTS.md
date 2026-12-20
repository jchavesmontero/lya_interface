# lya_interface

This package implements the full cup1d P1D likelihood in a Cobaya dependency
graph. cupix, Vega, and the compressed likelihood are out of scope.

- Write new or updated docstrings in NumPy/numpydoc style: use a concise summary and appropriate sections such as `Parameters`, `Returns`, `Raises`, `Notes`, and `Examples`, with dashed section underlines. Document parameter types, defaults, array shapes, and scientific units where relevant. Do not add empty or irrelevant sections or perform unrelated bulk docstring rewrites.

- Function signatures should not use a bare `*` to separate positional and keyword-only arguments. Prefer ordinary positional-or-keyword parameters, including optional parameters with defaults. Preserve existing public API compatibility unless a signature change is explicitly requested; do not perform unrelated bulk rewrites. This does not prohibit `*args` or `**kwargs` when needed.

- Keep cosmology, IGM/projection, and observation/likelihood dependencies separate.
- Consult maintained sibling AGENTS.md and conventions before upstream edits.
- Never create a second CAMB calculation during interface evaluation.
- Keep provider snapshots immutable, point-specific and independent of provider state.
- Reuse upstream kernels and observation/covariance helpers; do not copy them here.
- Do not retrain or regenerate archives, covariance, or bundled weights.
- Native scientific assets are external and trusted; report missing validation.
- Use apply_patch for edits. Preserve native scalar and batch return contracts.
- Run `pytest -q`: one scientific test, the DR1 baseline chi2 through the Cobaya
  route against its stored reference. Record exact revisions.
- User-facing examples are generated from cup1d CM2026 YAMLs (`scripts/config_from_cup1d.py`;
  forest_mpg_gp or lace_mpg) and preserve native blinding. Regenerate them after a
  native configuration change (the `native_fingerprint` check enforces it).
- How one evaluation is assembled: `docs/likelihood_evaluation.rst`.
  Keep the small unblinded validation_demo separate; never substitute it for a
  baseline analysis or silently disable missing calibrated covariance.

## NERSC terminal rule (NERSC staff request, 2026-12-18)

- Never send commands to the user's Terminal panel (`run_in_terminal`, `open_terminal_tab` with a command): the
  desktop app wraps them in a prefix that switches off shell-history recording, which NERSC flags as potentially
  malicious. For git push/pull and anything else that needs the user's ssh-agent, put the command in a bash block
  and ask the user to type it themselves.
- Never touch shell-history settings or files in any way, and never hide or work around logging or monitoring.
- `~/.claude/settings.json` denies the Terminal-panel tools, and a PreToolUse hook
  (`~/.claude/hooks/block_history_tampering.py`) blocks them and any history-related command: never disable or
  bypass either.
