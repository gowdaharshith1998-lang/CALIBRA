# OMNIX MVP sidecar

Phase 7.0. A thin Python sidecar that consults the Calibra memory layer
before an AI coding suggestion fires.

The full OMNIX product is a VS Code extension shipped through the
Marketplace (Phase 8.0). This sidecar is the wedge: a pytest-testable
CLI that reads the global + project Calibra brains, runs `recall`, and
injects calibrated facts into the user's prompt.

## Usage

```
omnix recall-and-augment "<prompt>" \
    [--max-beliefs N] \
    [--confidence-floor F] \
    [--working-dir PATH]
```

The augmented prompt is written to stdout. With an empty brain the
sidecar prints the original prompt verbatim and exits 0 — the consumer
(the VS Code extension) can pipe stdout straight into its completion
request unconditionally.

## Injection format

```
Known facts (from Calibra memory layer):
- user_lang: top=python (confidence: 0.82, reliability: 0.91)
- ...

User prompt:
<original prompt>
```

A confidence floor (default 0.30) drops low-confidence beliefs before
formatting; if none survive, the original prompt is returned unchanged
with no injection block.

## Programmatic API

```python
from pathlib import Path
from omnix import recall_and_augment

result = recall_and_augment(
    prompt="what language does this project use?",
    working_dir=Path.cwd(),
    max_beliefs=10,
    confidence_floor=0.3,
)
print(result.augmented_prompt)
```
