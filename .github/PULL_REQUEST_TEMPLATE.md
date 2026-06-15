<!-- Thanks for contributing to Calibra. Please fill out the sections below. -->

## Summary

<!-- What does this change do, and why? -->

## Related issues

<!-- e.g. Closes #123 -->

## Changes

<!-- Bullet the key changes a reviewer should look at. -->

-

## Testing

<!-- Commands you ran and their result. -->

```bash
uv run --extra dev pytest brain/tests -q
```

## Checklist

- [ ] `ruff check .` passes
- [ ] `ruff format .` applied
- [ ] Tests added or updated for the change
- [ ] `brain/tests` (and `omnix/tests` if relevant) pass locally
- [ ] Docs/CHANGELOG updated where user-facing behavior changed
- [ ] No secrets, credentials, or local runtime artifacts committed
