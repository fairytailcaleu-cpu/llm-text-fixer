"""Testes unitários do pacote llm-text-fixer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_text_fixer import TextFixer, fix_en, fix_ptbr, fix_with_report  # noqa: E402


class TestLLMTextFixer(unittest.TestCase):
    def test_ptbr_generic_fixes_and_quote_protection(self) -> None:
        raw = 'Atravez olha para a porta ,.A porta abre -se aonde está a chave a beira do abismo e as vezes olhou a esquerda e diz:" Olá ! ".'
        fixed = fix_ptbr(raw, protected_names={"Atravez"})
        self.assertEqual(
            fixed,
            'Atravez olha para a porta. A porta abre-se onde está a chave à beira do abismo e às vezes olhou à esquerda e diz: "Olá!".',
        )

    def test_ptbr_domain_extension(self) -> None:
        fixer = TextFixer(ptbr_plural_nouns=("goblin", "baú"), enable_optional_nlp=False)
        self.assertEqual(fixer.fix_ptbr("Dois goblin abriram três baú."), "Dois goblins abriram três baús.")

    def test_en_generic_fixes_and_domain_extension(self) -> None:
        fixed = fix_en("I has two doors in teh enviroment wich I beleive are locked.")
        self.assertEqual(fixed, "I have two doors in the environment which I believe are locked.")

        fixer = TextFixer(en_plural_nouns=("goblins",), enable_optional_nlp=False)
        self.assertEqual(fixer.fix_en("It don't matter if they doesn't see much goblins."), "It doesn't matter if they don't see many goblins.")

    def test_fix_with_report(self) -> None:
        rep = fix_with_report("Você encontra um outra saída..", language="pt-BR")
        self.assertTrue(rep["changed"])
        self.assertEqual(rep["text"], "Você encontra uma outra saída.")

    def test_ptbr_crase_prohibition_verbs_and_punctuation(self) -> None:
        fixer = TextFixer(enable_optional_nlp=False)
        raw = "Ele começou à correr porisso nao viu ( o muro ) e bloquea o caminho.....ele perguntou por que ?"
        self.assertEqual(
            fixer.fix_ptbr(raw),
            "Ele começou a correr por isso não viu (o muro) e bloqueia o caminho... ele perguntou por quê?",
        )

    def test_en_contractions_pronoun_i_and_typos(self) -> None:
        fixer = TextFixer(enable_optional_nlp=False)
        raw = "i think we shouldnt stop now because we didnt see that wierd freind accross the hall."
        self.assertEqual(
            fixer.fix_en(raw),
            "I think we shouldn't stop now because we didn't see that weird friend across the hall.",
        )

    def test_ptbr_verbs_impersonal_haber_and_repeated_crase(self) -> None:
        fixer = TextFixer(enable_optional_nlp=False)
        raw = "Ele interviu à partir de ontem e ficaram frente à frente; devem haver mudanças e nem se quer manteu o acordo."
        self.assertEqual(
            fixer.fix_ptbr(raw),
            "Ele interveio a partir de ontem e ficaram frente a frente; deve haver mudanças e nem sequer manteve o acordo.",
        )

    def test_en_their_there_and_u_sound_article(self) -> None:
        fixer = TextFixer(enable_optional_nlp=False)
        raw = "Their is an unique key inspite of everything, everytime we check."
        self.assertEqual(
            fixer.fix_en(raw),
            "There is a unique key in spite of everything, every time we check.",
        )

    def test_protects_code_and_urls_while_fixing_pleonasms_and_meio(self) -> None:
        fixer = TextFixer(enable_optional_nlp=False)
        raw = (
            "—Olá! A porta estava meia aberta há dois anos atrás. "
            "Veja `dont_touch_this( a ,b )` e https://example.com/atravez/nao_mexer para evitar perca de tempo."
        )
        self.assertEqual(
            fixer.fix_ptbr(raw),
            "— Olá! A porta estava meio aberta há dois anos. "
            "Veja `dont_touch_this( a ,b )` e https://example.com/atravez/nao_mexer para evitar perda de tempo.",
        )

        en_raw = "All of the sudden, wait for awhile, per say, etc. `i didnt` https://example.com/teh"
        self.assertEqual(
            fixer.fix_en(en_raw),
            "All of a sudden, wait for a while, per se, etc. `i didnt` https://example.com/teh",
        )

    def test_mal_mau_emails_and_cli(self) -> None:
        from llm_text_fixer.__main__ import main

        fixer = TextFixer(enable_optional_nlp=False)
        self.assertEqual(
            fixer.fix_ptbr("Ele estava mau-humorado e com mal humor; escreva para user@example.com."),
            "Ele estava mal-humorado e com mau humor; escreva para user@example.com.",
        )
        self.assertEqual(
            fixer.fix_en("It is more easier not to loose hope."),
            "It is easier not to lose hope.",
        )
        self.assertEqual(main(["--no-nlp", "--lang", "pt-BR", "Voce tambem."]), 0)


if __name__ == "__main__":
    unittest.main()
