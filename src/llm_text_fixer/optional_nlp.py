"""Integrações opcionais com GECToR (ONNX) e LanguageTool."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set

_LT_INSTANCE: Any = None
_LT_INIT_ATTEMPTED = False
_GECTOR_INSTANCES: Dict[str, Any] = {}
_GECTOR_INIT_ATTEMPTED: Dict[str, bool] = {}


def apply_optional_languagetool(
    text: str,
    protected_names: Set[str],
    *,
    env_var: str = "LLM_TEXT_FIXER_USE_LANGUAGETOOL",
    fallback_env_var: str = "TEXTINT_USE_LANGUAGETOOL",
    language: str = "pt-BR",
) -> str:
    """Aplica LanguageTool em modo conservador apenas se habilitado e instalado."""
    global _LT_INSTANCE, _LT_INIT_ATTEMPTED
    enabled = (
        os.getenv(env_var, "").strip() == "1"
        or os.getenv(fallback_env_var, "").strip() == "1"
    )
    if not enabled:
        return text
    if not _LT_INIT_ATTEMPTED:
        _LT_INIT_ATTEMPTED = True
        try:
            import language_tool_python  # type: ignore

            _LT_INSTANCE = language_tool_python.LanguageTool(language)
        except Exception:
            _LT_INSTANCE = None
    if _LT_INSTANCE is None:
        return text
    try:
        matches = _LT_INSTANCE.check(text)
    except Exception:
        return text

    out = text
    lower_protected = {p.lower() for p in protected_names}
    for m in reversed(matches):
        repls = getattr(m, "replacements", None) or []
        if len(repls) != 1:
            continue
        offset = int(getattr(m, "offset", -1))
        length = int(getattr(m, "errorLength", 0))
        if offset < 0 or length <= 0 or offset + length > len(out):
            continue
        frag = out[offset : offset + length]
        if frag.lower() in lower_protected or any(p in frag.lower() for p in lower_protected):
            continue
        if length > 24 or len(repls[0]) > 28:
            continue
        out = out[:offset] + repls[0] + out[offset + length :]
    return out


def _get_gector(
    repo_id: str,
    env_var: str,
    *,
    local_dir: Optional[Path] = None,
) -> Any:
    """Carrega preguiçosamente um modelo proofbird GECToR ONNX."""
    flag = os.getenv(env_var, "").strip().lower()
    if flag == "0":
        return None
    if _GECTOR_INIT_ATTEMPTED.get(repo_id):
        return _GECTOR_INSTANCES.get(repo_id)
    _GECTOR_INIT_ATTEMPTED[repo_id] = True
    try:
        import importlib.util
        from huggingface_hub import snapshot_download

        if (
            local_dir is not None
            and (local_dir / "quickstart.py").is_file()
            and (local_dir / "model.onnx").is_file()
        ):
            model_dir = str(local_dir)
        else:
            local_only = flag != "1"
            model_dir = snapshot_download(
                repo_id,
                local_dir=str(local_dir) if (local_dir is not None and not local_only) else None,
                local_files_only=local_only,
            )
        qs_path = Path(model_dir) / "quickstart.py"
        if not qs_path.is_file():
            return None
        spec = importlib.util.spec_from_file_location(
            f"proofbird_gector_{repo_id.split('/')[-1].replace('-', '_')}",
            qs_path,
        )
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _GECTOR_INSTANCES[repo_id] = mod.Gector(model_dir)
    except Exception:
        _GECTOR_INSTANCES[repo_id] = None
    return _GECTOR_INSTANCES.get(repo_id)


def apply_gector_with_protected(
    text: str,
    protected_names: Set[str],
    *,
    repo_id: str,
    env_var: str,
    apply_outside_quotes_fn: Callable[[str, Callable[[str], str]], str],
    local_dir: Optional[Path] = None,
) -> str:
    """Aplica proofbird GECToR fora de aspas preservando palavras protegidas."""
    gector = _get_gector(repo_id, env_var, local_dir=local_dir)
    if gector is None or not text:
        return text

    def _correct_segment(seg: str) -> str:
        if not seg or not seg.strip():
            return seg
        lead_ws = seg[: len(seg) - len(seg.lstrip())]
        trail_ws = seg[len(seg.rstrip()) :]
        core = seg.strip()
        present = [n for n in protected_names if n and n in core]
        try:
            res = gector.correct(core)
            corr = res[0] if isinstance(res, tuple) else str(res)
        except Exception:
            return seg
        if not corr or any(n not in corr for n in present):
            return seg
        if core[0].islower() and corr[0].isupper() and core[1:4].lower() == corr[1:4].lower():
            corr = corr[0].lower() + corr[1:]
        return f"{lead_ws}{corr}{trail_ws}"

    return apply_outside_quotes_fn(text, _correct_segment)
