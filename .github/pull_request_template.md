## Summary

<!-- Describe what changed and why. Link related issues with `Closes #N`. -->

## Verification

<!-- Exact commands run (e.g., `make check`, targeted pytest) and observed results. -->

## Checklist

- [ ] `make check` (`ruff check .` and `pytest`) passes cleanly
- [ ] New and modified code paths have 100% diff test coverage (including edge and error paths)
- [ ] Security self-check passed (no `shell=True`, parameterized SQL, escaped HTML/URLs, bounded paths, no secrets)
- [ ] Relevant documentation (`README.md`, `docs/`, `SECURITY.md`, `AGENTS.md`) updated if behavior or config changed
