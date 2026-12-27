"""Interface de linha de comando (CLI) para o llm-text-fixer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .core import TextFixer


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-text-fixer",
        description="Corretor determinístico para textos gerados por LLMs/SLMs (PT-BR e EN).",
    )
    parser.add_argument("text", nargs="?", help="Texto de entrada (ou leia de stdin / --file).")
    parser.add_argument("-f", "--file", help="Arquivo de texto para corrigir.")
    parser.add_argument("-l", "--lang", default="pt-BR", help="Idioma: pt-BR (padrão) ou en.")
    parser.add_argument("--no-nlp", action="store_true", help="Desativa GECToR e LanguageTool opcionais.")
    parser.add_argument("--json", action="store_true", help="Imprime relatório JSON com texto e flag changed.")
    args = parser.parse_args(argv)

    if args.file:
        raw = Path(args.file).read_text(encoding="utf-8")
    elif args.text is not None:
        raw = args.text
    else:
        raw = sys.stdin.read()

    fixer = TextFixer(enable_optional_nlp=not args.no_nlp)
    report = fixer.fix_with_report(raw, language=args.lang)
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print(report["text"], end="" if raw.endswith("\n") else "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
