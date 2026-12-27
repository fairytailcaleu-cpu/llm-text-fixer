# llm-text-fixer

Corretor determinístico, conservador e ultrarrápido (`< 1 ms`) para pós-processamento de textos gerados por LLMs e SLMs locais em **Português (PT-BR)** e **Inglês (EN)**.

Originalmente extraído do motor narrativo do projeto `rpgint`, o `llm-text-fixer` foca em corrigir erros objetivos de ortografia, conjugação, concordância, crase e pontuação sem alterar o estilo literário, sem reescrever frases e sem corromper diálogos ou nomes próprios.

## Recursos

- **Zero dependências obrigatórias:** camada determinística escrita apenas com `re` e `typing` da biblioteca padrão.
- **Preservação de diálogos:** regras de concordância e estilo são aplicadas apenas fora de aspas (`"..."` e `“...”`).
- **Proteção de entidades/nomes próprios:** mascara nomes próprios e termos protegidos antes de aplicar qualquer regra.
- **Regras de domínio extensíveis:** permite injetar dicionários e regras regex do seu domínio (RPG, jurídico, médico, técnico, etc.) sem poluir o núcleo.
- **Ganchos opcionais de NLP:** suporte opcional a `proofbird` GECToR (ONNX) e `language_tool_python`.

## Instalação

```bash
pip install -e .
```

## Uso rápido

```python
from llm_text_fixer import fix_ptbr, fix_en, fix_with_report, TextFixer

texto = 'A porta abre -se aonde está a chave a beira do abismo e diz:" Olá ! ".'
corrigido = fix_ptbr(texto, protected_names={"Abismo"})

# Com regras de domínio customizadas
fixer = TextFixer(
    ptbr_plural_nouns=("goblin", "orc", "baú"),
    en_plural_nouns=("goblin", "orc"),
)
print(fixer.fix_ptbr("Dois goblin entraram."))  # "Dois goblins entraram."

# Relatório com flag de alteração
report = fix_with_report("Você encontra um outra saída..", language="pt-BR")
# {"text": "Você encontra uma outra saída.", "changed": True}
```
