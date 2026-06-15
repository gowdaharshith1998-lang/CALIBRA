"""Convert the official LoCoMo-10 schema to the runner's expected shape.

Source: https://github.com/snap-research/locomo/blob/main/data/locomo10.json
       (Maharana et al., ACL 2024 — "Evaluating Very Long-Term
        Conversational Memory of LLM Agents")

Source schema per record:
    {
      "sample_id": "conv-XX",
      "qa": [{"question", "answer", "evidence", "category"}, ...],
      "conversation": {
         "speaker_a", "speaker_b",
         "session_1_date_time", "session_1": [{"speaker", "dia_id", "text"}],
         "session_2_date_time", "session_2": [...], ...
      },
      ...
    }

Runner schema:
    [{
      "conversation_id": "conv-XX",
      "turns": [{"role": "user"|"assistant", "text": "..."}, ...],
      "questions": [{"id": "...", "text": "...", "answer": "..."}]
    }, ...]

Speaker mapping: speaker_a → "user" (so the Calibra arm's observe_turn
ingests speaker_a's biography turns, which is where the LoCoMo questions
typically anchor). speaker_b → "assistant".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def convert(src: Path, dst: Path) -> None:
    with open(src) as f:
        raw = json.load(f)

    out: list[dict] = []
    for c in raw:
        conv = c["conversation"]
        speaker_a = conv["speaker_a"]
        # Iterate sessions in order. Keys look like session_1, session_2, ...
        # plus session_N_date_time markers we ignore.
        session_keys = sorted(
            (k for k in conv.keys() if k.startswith("session_") and not k.endswith("date_time")),
            key=lambda k: int(k.split("_")[1]),
        )
        turns: list[dict] = []
        for sk in session_keys:
            for t in conv[sk]:
                role = "user" if t["speaker"] == speaker_a else "assistant"
                # text may have audio/img markers — keep as-is.
                turns.append({"role": role, "text": t["text"]})

        questions: list[dict] = []
        for i, qa in enumerate(c.get("qa", [])):
            # Keep only QA pairs with a string answer; some categories carry
            # list answers (multi-choice) — coerce to string for scoring.
            answer = qa.get("answer", "")
            if not isinstance(answer, str):
                answer = json.dumps(answer)
            questions.append(
                {
                    "id": f"{c['sample_id']}-q{i}",
                    "text": qa["question"],
                    "answer": str(answer),
                    "category": qa.get("category", "unknown"),
                }
            )

        out.append(
            {
                "conversation_id": c["sample_id"],
                "turns": turns,
                "questions": questions,
            }
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"wrote {len(out)} conversations, "
        f"{sum(len(c['turns']) for c in out)} turns, "
        f"{sum(len(c['questions']) for c in out)} questions, "
        f"to {dst}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: convert_locomo10.py <src> <dst>", file=sys.stderr)
        raise SystemExit(2)
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
