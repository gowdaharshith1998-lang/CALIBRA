"""Global workspace — broadcast state for attention / uncertainty.

References:
- Bernard J. Baars (1988). *A Cognitive Theory of Consciousness.*
- Stanislas Dehaene (2014). *Consciousness and the Brain.*
- VanRullen & Kanai (2021). "Deep Learning and the Global Workspace Theory."
  *Trends in Cognitive Sciences* — global workspace as shared bottleneck.
"""

from brain.workspace.state import WorkspaceState
from brain.workspace.workspace import Workspace

__all__ = ["WorkspaceState", "Workspace"]
