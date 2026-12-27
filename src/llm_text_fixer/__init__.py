"""Corretor determinístico e conservador para saídas de LLMs/SLMs em PT-BR e EN."""

from .core import (
    TextFixer,
    apply_outside_quotes,
    fix_en,
    fix_ptbr,
    fix_with_report,
    mask_protected_names,
    unmask_protected_names,
)

__all__ = [
    "TextFixer",
    "apply_outside_quotes",
    "fix_en",
    "fix_ptbr",
    "fix_with_report",
    "mask_protected_names",
    "unmask_protected_names",
]

__version__ = "0.1.0"
