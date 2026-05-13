"""
Demo — interactive curiosity loop.

The brain has questions. You answer them. Beliefs update. Brain re-ranks.
Repeat until you quit (Ctrl-C or 'q').

Same brain we'll wire to SmolLM2 in Week 5. The only difference there
will be: SmolLM2 turns brain state into English questions, and parses
your typed English back into structured updates.

Run with:
    python3 brain/demo_curiosity_loop.py
"""

import sys
import os
import re
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.curiosity import rank_questions, Question
from brain.memory.persistence import save


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def banner(text):
    print()
    print("=" * 72)
    print(f"  {text}")
    print("=" * 72)


def small_banner(text):
    print()
    print("─" * 72)
    print(f"  {text}")
    print("─" * 72)


def show_belief_state(net, label="BRAIN STATE"):
    """Print every belief's current state, sorted by confidence."""
    rows = []
    for name, belief in net.beliefs.items():
        if isinstance(belief, CategoricalBelief):
            best, prob = belief.predict()
            best_str = f"{best!r}({prob:.2f})" if best else "—"
        else:
            mu, sigma = belief.predict()
            best_str = f"μ={mu:.2f}±{sigma:.2f}" if belief.n_updates > 0 else "—"
        rows.append((name, belief.confidence(), best_str, belief.n_updates))
    rows.sort(key=lambda r: -r[1])  # most confident first
    
    print(f"\n  {label}:")
    print(f"  {'belief':<30} {'confidence':>12} {'best guess':<30} {'updates':>8}")
    print(f"  {'-'*30} {'-'*12} {'-'*30} {'-'*8}")
    for name, conf, guess, n in rows:
        print(f"  {name:<30} {conf:>12.2f} {guess:<30} {n:>8}")


def render_question(idx, q: Question) -> str:
    """Format a Question for human display.
    
    Handles two special cases:
    - Categorical sentinel [None]: belief has zero categories, brain has
      no idea — show "any text" rather than the literal None.
    - Wide-spread Gaussian default (e.g. ±47k): mathematically correct
      but visually nonsense. Show "any number" instead.
    """
    # Detect sentinel/default cases
    is_uninformative_categorical = (
        q.belief_type == "categorical" and q.candidate_values == [None]
    )
    is_uninformative_gaussian = (
        q.belief_type == "gaussian"
        and len(q.candidate_values) >= 2
        and max(abs(c) for c in q.candidate_values) > 1000
    )
    
    if is_uninformative_categorical:
        candidates = "(any text — brain has no prior categories)"
        guess_str = "no current guess"
    elif q.belief_type == "categorical":
        candidates = ", ".join(str(c) for c in q.candidate_values[:5])
        guess_str = f"current guess: {q.current_best_guess!r}"
    elif is_uninformative_gaussian:
        candidates = "(any number — brain has no prior estimate)"
        guess_str = "no current guess"
    else:
        candidates = ", ".join(f"{c:.1f}" for c in q.candidate_values[:5])
        guess_str = (
            f"current guess: ~{q.current_best_guess:.2f}"
            if q.current_best_guess is not None
            else "no current guess"
        )
    
    return (
        f"  [{idx}] {q.belief_name}\n"
        f"      {guess_str}, confidence={q.current_confidence:.2f}\n"
        f"      candidates: {candidates}\n"
        f"      EIG={q.expected_information_gain:.4f}"
    )


# Regex matches signed decimals/integers, including ranges like "6-7"
# We pick the first number found, or for ranges, the midpoint.
_NUMBER_RX = re.compile(r"-?\d+(?:\.\d+)?")


def parse_answer(belief, raw: str):
    """Parse a typed answer into the right type for the belief.
    
    For Gaussian beliefs, accepts:
      - Strict numbers: "30", "40.5", "-3"
      - Numbers with units/qualifiers: "30 hours", "40+", "around 50"
      - Ranges: "6-7" → 6.5, "10 to 15" → 12.5
    
    Returns None only if zero numbers found in the input.
    """
    raw = raw.strip()
    if not raw:
        return None
    
    if isinstance(belief, CategoricalBelief):
        # For categoricals, normalize to lowercase first word for stability
        # so "Python" and "python" don't become two distinct categories.
        return raw.lower().split()[0] if raw else raw
    
    elif isinstance(belief, Belief):
        # Try strict float first (fast path)
        try:
            return float(raw)
        except ValueError:
            pass
        
        # Extract all numbers from the string
        numbers = _NUMBER_RX.findall(raw)
        if not numbers:
            return None
        
        try:
            values = [float(n) for n in numbers]
        except ValueError:
            return None
        
        if len(values) == 1:
            return values[0]
        # Range or multiple numbers → use midpoint
        # (If user typed "6-7 weeks" we get [6, 7] → 6.5)
        # (If user typed "around 30 to 35" we get [30, 35] → 32.5)
        return (values[0] + values[-1]) / 2.0
    
    return None


# ─────────────────────────────────────────────────────────────────
# Build a starting brain
# ─────────────────────────────────────────────────────────────────

def build_initial_brain():
    """A small starting brain about Hg and Calibra, with mixed knowledge."""
    net = BeliefNetwork()
    
    # Categorical beliefs — some known, some uncertain
    net.add_belief(CategoricalBelief(name="user_name"))
    net.add_belief(CategoricalBelief(name="user_role"))
    net.add_belief(CategoricalBelief(name="current_focus"))
    net.add_belief(CategoricalBelief(name="favorite_language"))
    net.add_belief(CategoricalBelief(name="primary_goal_q2"))
    
    # Continuous beliefs
    net.add_belief(Belief(name="hours_per_week_on_calibra"))
    net.add_belief(Belief(name="weeks_until_v2_launch"))
    net.add_belief(Belief(name="velocity_multiplier"))
    
    # Connect related concepts (sideways edges, same as before)
    net.connect("user_role", "current_focus", weight=0.6)
    net.connect("current_focus", "primary_goal_q2", weight=0.7)
    net.connect("hours_per_week_on_calibra", "velocity_multiplier", weight=0.4)
    net.connect("hours_per_week_on_calibra", "weeks_until_v2_launch", weight=0.5)
    
    # Seed a few things the brain already knows (from prior conversation)
    net.update("user_name", evidence_value="Hg",
               evidence_precision_or_weight=10.0, propagate=False)
    net.update("user_role", evidence_value="founder",
               evidence_precision_or_weight=8.0, propagate=False)
    
    # Slight knowledge of a few more, but uncertain
    net.update("current_focus", evidence_value="Calibra",
               evidence_precision_or_weight=2.0, propagate=False)
    net.update("hours_per_week_on_calibra", evidence_value=40.0,
               evidence_precision_or_weight=0.3, propagate=False)
    
    # Things the brain has NO information about — these should rank highest
    # weeks_until_v2_launch — never updated
    # velocity_multiplier — never updated
    # primary_goal_q2 — empty
    # favorite_language — empty
    
    return net


# ─────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────

def main():
    banner("CURIOSITY LOOP DEMO")
    print()
    print("  The brain will pick questions to ask you. You answer in plain text.")
    print("  Numerical questions: type a number. Categorical: type a word.")
    print("  Type 'q' to quit, 's' to save brain state, '?' to show full state.")
    
    net = build_initial_brain()
    show_belief_state(net, "STARTING BRAIN")
    
    turn = 0
    asked_history = set()  # belief names already asked this session
    
    while True:
        turn += 1
        small_banner(f"TURN {turn}")
        
        questions = rank_questions(
            net,
            k=5,
            confidence_threshold=0.7,
        )
        
        # Filter out things we just asked (simple session-level dedup)
        fresh_questions = [q for q in questions if q.belief_name not in asked_history]
        
        if not fresh_questions:
            print("\n  Brain has no more questions to ask.")
            print("  All beliefs are either confident or we've covered them this session.")
            break
        
        # Show top 3 to choose from (or all if fewer)
        display = fresh_questions[:3]
        print(f"\n  Brain wants to ask one of these (ranked by expected info gain):")
        print()
        for i, q in enumerate(display):
            print(render_question(i + 1, q))
            print()
        
        # User picks which to answer (or types something else)
        try:
            print()
            print(f"  → Type 1, 2, or 3 to answer that question.")
            print(f"    Other commands: q=quit, s=save, ?=show full state")
            raw = input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n  Stopped by user.")
            break
        
        if raw == "q":
            break
        if raw == "?":
            show_belief_state(net, "CURRENT BRAIN STATE")
            continue
        if raw == "s":
            save_path = Path(os.path.expanduser(
                "~/brain-experiments/curiosity_demo_state.json"
            ))
            save(net, save_path)
            print(f"  Saved brain to {save_path}")
            continue
        
        # Parse pick
        try:
            pick = int(raw)
            if not (1 <= pick <= len(display)):
                print(f"  Invalid pick. Choose 1-{len(display)}.")
                continue
        except ValueError:
            print(f"  Didn't understand '{raw}'. Try a number, 'q', 's', or '?'.")
            continue
        
        chosen = display[pick - 1]
        belief = net.get(chosen.belief_name)
        
        # Capture before state
        confidence_before = belief.confidence()
        if isinstance(belief, CategoricalBelief):
            guess_before = belief.predict()
        else:
            guess_before = belief.predict()
        
        # Get the answer
        try:
            answer_raw = input(
                f"\n  → Brain asks: 'What is {chosen.belief_name}?' "
                f"(or 'skip')\n  Your answer: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n  Stopped by user.")
            break
        
        if answer_raw.lower() in ("skip", ""):
            print("  Skipped.")
            asked_history.add(chosen.belief_name)
            continue
        
        parsed = parse_answer(belief, answer_raw)
        if parsed is None:
            print(f"  Couldn't parse {answer_raw!r} as a number. Skipping.")
            asked_history.add(chosen.belief_name)
            continue
        
        # Apply the update with high precision — user-provided answer
        # is treated as ground truth, so confidence should jump meaningfully.
        # Higher precision = bigger confidence shift per answer.
        net.update(
            chosen.belief_name,
            evidence_value=parsed,
            evidence_precision_or_weight=50.0,
            propagate=True,
        )
        
        # Show what happened
        confidence_after = belief.confidence()
        if isinstance(belief, CategoricalBelief):
            guess_after = belief.predict()
        else:
            guess_after = belief.predict()
        
        print(f"\n  Brain updated:")
        print(f"     confidence:  {confidence_before:.3f}  →  {confidence_after:.3f}")
        print(f"     best guess:  {guess_before}  →  {guess_after}")
        
        asked_history.add(chosen.belief_name)
    
    # Wrap up
    banner("SESSION COMPLETE")
    show_belief_state(net, "FINAL BRAIN STATE")
    print()
    print(f"  Turns: {turn}")
    print(f"  Questions asked: {len(asked_history)}")
    print()
    print("  This is the loop SmolLM2 will plug into in Week 5.")
    print("  The model becomes the translator: brain state → English question,")
    print("  English response → structured update. Brain logic stays the same.")
    print()


if __name__ == "__main__":
    main()
