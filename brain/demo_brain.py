"""
Demo — a small brain about Hg and Calibra.

Uses the foundation we built (Belief, CategoricalBelief, BeliefNetwork,
persistence) to model real concepts and watch propagation work.

Not a unit test. An integration demonstration. Run with:

    python3 brain/demo_brain.py
"""

import sys
import os
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.memory.persistence import save, load, save_summary


def banner(text):
    print()
    print("=" * 70)
    print(f"  {text}")
    print("=" * 70)


def show_belief(net, name, label=None):
    """Print a single belief's current state."""
    b = net.get(name)
    if b is None:
        print(f"  [{label or name}] (not in network)")
        return
    label = label or name
    if isinstance(b, CategoricalBelief):
        cat, prob = b.predict()
        print(f"  [{label}] best={cat!r} p={prob:.2f} "
              f"confidence={b.confidence():.2f} n={b.n_updates}")
    else:
        mu, sigma = b.predict()
        print(f"  [{label}] μ={mu:.2f} ± {sigma:.2f} "
              f"confidence={b.confidence():.2f} n={b.n_updates}")


def feed_evidence(net, name, value, weight, description):
    """Apply evidence and report what propagated."""
    print(f"\n  [evidence] {description}")
    surprises = net.update(name, evidence_value=value,
                           evidence_precision_or_weight=weight, propagate=True)
    
    direct = surprises.get(name, 0)
    propagated = {k: v for k, v in surprises.items() if k != name}
    
    surprise_repr = "inf" if direct == float('inf') else f"{direct:.2f}"
    print(f"     → {name} updated (surprise={surprise_repr})")
    
    if propagated:
        for neighbor, surprise in propagated.items():
            edge_weight = net.edge_weight(name, neighbor)
            s_repr = "inf" if surprise == float('inf') else f"{surprise:.2f}"
            print(f"     → propagated to {neighbor} "
                  f"(edge {edge_weight:.1f}, surprise={s_repr})")


# ─────────────────────────────────────────────────────────────────
# 1. Build the brain
# ─────────────────────────────────────────────────────────────────

banner("BUILDING BRAIN")

net = BeliefNetwork()

# Categorical beliefs about Hg
net.add_belief(CategoricalBelief(name="user_name"))
net.add_belief(CategoricalBelief(name="current_focus"))
net.add_belief(CategoricalBelief(name="user_role"))

# Continuous beliefs about activity
net.add_belief(Belief(name="hours_on_calibra_today"))
net.add_belief(Belief(name="velocity_multiplier"))

# Categorical beliefs about projects
net.add_belief(CategoricalBelief(name="project_calibra"))
net.add_belief(CategoricalBelief(name="project_omnix"))

# Categorical beliefs about concepts
net.add_belief(CategoricalBelief(name="domain"))

# Connect concepts that should associate
# Hg → his work
net.connect("user_name", "current_focus", weight=0.4)
net.connect("user_name", "user_role", weight=0.6)
# Focus → projects
net.connect("current_focus", "project_calibra", weight=0.9)
net.connect("current_focus", "project_omnix", weight=0.7)
# Projects → domain
net.connect("project_calibra", "domain", weight=0.8)
net.connect("project_omnix", "domain", weight=0.5)
# Activity beliefs
net.connect("hours_on_calibra_today", "velocity_multiplier", weight=0.3)

print(f"\n  Initial state: {net}")
print(f"  Summary: {save_summary(net)}")


# ─────────────────────────────────────────────────────────────────
# 2. Feed evidence — simulate a day of interaction
# ─────────────────────────────────────────────────────────────────

banner("FEEDING EVIDENCE")

feed_evidence(net, "user_name", "Hg", weight=10.0,
              description="User identifies as 'Hg' (very high precision)")
feed_evidence(net, "user_role", "founder", weight=8.0,
              description="User states they are a solo founder")
feed_evidence(net, "current_focus", "Calibra", weight=8.0,
              description="User says they're working on Calibra today")
feed_evidence(net, "project_calibra", "runtime_governance", weight=10.0,
              description="Calibra defined as runtime AI governance")
feed_evidence(net, "project_omnix", "code_intelligence", weight=10.0,
              description="OMNIX defined as code intelligence + IDE")
feed_evidence(net, "domain", "ai_safety", weight=5.0,
              description="Both projects in AI safety domain")
feed_evidence(net, "hours_on_calibra_today", 6.5, weight=3.0,
              description="Worked 6.5 hours on Calibra today")
feed_evidence(net, "velocity_multiplier", 7.0, weight=2.0,
              description="Velocity ~7x normal founder pace")


# ─────────────────────────────────────────────────────────────────
# 3. Inspect what the brain knows
# ─────────────────────────────────────────────────────────────────

banner("BRAIN STATE")

print()
print("  About the user:")
show_belief(net, "user_name", "name")
show_belief(net, "user_role", "role")
show_belief(net, "current_focus", "focus")

print()
print("  About projects:")
show_belief(net, "project_calibra", "Calibra")
show_belief(net, "project_omnix", "OMNIX")
show_belief(net, "domain", "domain")

print()
print("  About activity (continuous):")
show_belief(net, "hours_on_calibra_today", "hours_today")
show_belief(net, "velocity_multiplier", "velocity")


# ─────────────────────────────────────────────────────────────────
# 4. Show what propagation actually did
# ─────────────────────────────────────────────────────────────────

banner("PROPAGATION EVIDENCE")

# user_name should have weak alphas for "Calibra" and "founder" 
# from propagation, even though we never directly told it those values
print()
name_belief = net.get("user_name")
print(f"  user_name's alphas after propagation:")
for cat, alpha in sorted(name_belief.alphas.items(),
                         key=lambda x: -x[1]):
    print(f"     {cat!r}: alpha={alpha:.3f}")
print()
print("  Note: 'Hg' got a direct update (high alpha). Other entries are")
print("  faint traces from associated beliefs propagating through edges.")


# ─────────────────────────────────────────────────────────────────
# 5. Save the brain to disk
# ─────────────────────────────────────────────────────────────────

banner("PERSISTENCE")

brain_file = Path(os.path.expanduser("~/brain-experiments/brain_state.json"))
print(f"\n  Saving brain to {brain_file}...")
save(net, brain_file)

file_size = brain_file.stat().st_size
print(f"  Saved. File size: {file_size} bytes")


# ─────────────────────────────────────────────────────────────────
# 6. Reload and verify
# ─────────────────────────────────────────────────────────────────

banner("RELOAD VERIFICATION")

print(f"\n  Loading brain from disk...")
loaded = load(brain_file)
print(f"  Loaded: {loaded}")

# Verify it knows what it knew
print()
print("  After reload — same beliefs?")
show_belief(loaded, "user_name", "name")
show_belief(loaded, "current_focus", "focus")
show_belief(loaded, "hours_on_calibra_today", "hours_today")

# Apply same update to both, prove they stay in sync
print()
print("  Functional check — apply same update to original AND loaded:")
net.update("hours_on_calibra_today", evidence_value=8.0,
           evidence_precision_or_weight=2.0, propagate=False)
loaded.update("hours_on_calibra_today", evidence_value=8.0,
              evidence_precision_or_weight=2.0, propagate=False)

orig_mu = net.get("hours_on_calibra_today").mu
loaded_mu = loaded.get("hours_on_calibra_today").mu
match = "✓" if orig_mu == loaded_mu else "✗"
print(f"     {match} original μ={orig_mu:.6f}, loaded μ={loaded_mu:.6f}")

if orig_mu == loaded_mu:
    print()
    print("  Brain survived save → load → update cycle bit-identically.")
    print("  Foundation working end-to-end.")


# ─────────────────────────────────────────────────────────────────
# 7. Done
# ─────────────────────────────────────────────────────────────────

banner("DEMO COMPLETE")

print()
print(f"  Brain saved at: {brain_file}")
print(f"  Size: {file_size} bytes")
print(f"  Beliefs: {save_summary(net)['beliefs']}")
print(f"  Edges: {save_summary(net)['edges']}")
print()
print("  This brain knows: who you are, what you work on, ")
print("  how those things relate, and how to remember it tomorrow.")
print()
