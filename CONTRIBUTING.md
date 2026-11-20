# Contributing

```bash
pip install -e ".[dev]"
make check          # ruff, mypy (strict), pytest with coverage
```

Rules that keep the results trustworthy:

1. **Every behaviour needs a test that can fail.** Tampering tests (change the future, assert the
   output does not move) are the model to copy.
2. **Numbers in `docs/RESULTS.md` come from `loadcast report`, never from an editor.**
3. **Choices that affect results are fixed before looking at test performance.** If you add an
   analysis after seeing results, label it exploratory and say so in `docs/DECISIONS.md`.
4. Conventional commit messages with a body that explains *why*.
