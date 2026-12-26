# path: src/juniorhome/__init__.py
#!/usr/bin/env python3
"""
JuniorHome - Sovereign Edge Orchestrator
"""

from .config import JuniorHomeConfig
from .datalake import DataLake
from .workflow_engine import WorkflowCycleError, WorkflowEngine, WorkflowNode, is_quant_window_et

try:
    from .plugin_loader import PluginLoader
    from .reporter import Reporter
    from .orchestrator import JuniorHomeOrchestrator
    from .agent_manager import AgentManager
except ImportError:  # Optional non-stdlib legacy adapters (e.g. requests) absent on stdlib-only hosts
    PluginLoader = None  # type: ignore[assignment,misc]
    Reporter = None  # type: ignore[assignment,misc]
    JuniorHomeOrchestrator = None  # type: ignore[assignment,misc]
    AgentManager = None  # type: ignore[assignment,misc]

__all__ = [
    "JuniorHomeConfig",
    "DataLake",
    "WorkflowEngine",
    "WorkflowNode",
    "WorkflowCycleError",
    "is_quant_window_et",
    "PluginLoader",
    "Reporter",
    "JuniorHomeOrchestrator",
    "AgentManager",
]
