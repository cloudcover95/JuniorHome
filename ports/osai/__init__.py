"""osai ports module: JuniorHome local module core: plain Python functions for the native app.

Protocol: goldend-osai-omega/1

Import as: from ports.osai import omega, prompts, guardrails, stock, catalogue, config, pagedata, agent, brain, mce

See INTERFACE.md for function names and return shapes.
"""
from . import config, omega, prompts, stock, catalogue, pagedata, guardrails, agent, brain, mce  # noqa: F401
