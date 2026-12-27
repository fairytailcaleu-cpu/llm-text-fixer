"""Núcleo determinístico de revisão gramatical e ortográfica para PT-BR e EN."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Set, Tuple

from .optional_nlp import apply_gector_with_protected, apply_optional_languagetool

Rule = Tuple[re.Pattern[str], Any]

_SAFE_PTBR_WORD_FIXES: Tuple[Rule, ...] = (
    (re.compile(r"\besfaquea\b", re.IGNORECASE), "esfaqueia"),
    (re.compile(r"\bpassea\b", re.IGNORECASE), "passeia"),
    (re.compile(r"\bclarea\b", re.IGNORECASE), "clareia"),
    (re.compile(r"\brecea\b", re.IGNORECASE), "receia"),
    (re.compile(r"\brodea\b", re.IGNORECASE), "rodeia"),
    (re.compile(r"\bsaborea\b", re.IGNORECASE), "saboreia"),
    (re.compile(r"\btatea\b", re.IGNORECASE), "tateia"),
    (re.compile(r"\bnortea\b", re.IGNORECASE), "norteia"),
    (re.compile(r"\bbloquea\b", re.IGNORECASE), "bloqueia"),
    (re.compile(r"\bnomea\b", re.IGNORECASE), "nomeia"),
    (re.compile(r"\bfrea\b", re.IGNORECASE), "freia"),
    (re.compile(r"\bansea\b", re.IGNORECASE), "anseia"),
    (re.compile(r"\bincendea\b", re.IGNORECASE), "incendeia"),
    (re.compile(r"\barrodea\b", re.IGNORECASE), "arrodeia"),
    (re.compile(r"\bbombea\b", re.IGNORECASE), "bombeia"),
    (re.compile(r"\bgolpea\b", re.IGNORECASE), "golpeia"),
    (re.compile(r"\brastrea\b", re.IGNORECASE), "rastreia"),
    (re.compile(r"\bcambalea\b", re.IGNORECASE), "cambaleia"),
    (re.compile(r"\bresbaldou\b", re.IGNORECASE), "escorreu"),
    (re.compile(r"\bcheguou\b", re.IGNORECASE), "chegou"),
    (re.compile(r"\bporisso\b", re.IGNORECASE), "por isso"),
    (re.compile(r"\bderrepente\b", re.IGNORECASE), "de repente"),
    (re.compile(r"\bcon[cs]erteza\b", re.IGNORECASE), "com certeza"),
    (re.compile(r"\bapartir\b", re.IGNORECASE), "a partir"),
    (re.compile(r"\bporenquanto\b", re.IGNORECASE), "por enquanto"),
    (re.compile(r"\boque\b", re.IGNORECASE), "o que"),
    (re.compile(r"\bem\s+v[eê]s\s+de\b", re.IGNORECASE), "em vez de"),
    (re.compile(r"\benv[eé]s\s+de\b", re.IGNORECASE), "em vez de"),
    (re.compile(r"\bnem\s+se\s+quer\b", re.IGNORECASE), "nem sequer"),
    (re.compile(r"\binterviu\b", re.IGNORECASE), "interveio"),
    (re.compile(r"\bmanteu\b", re.IGNORECASE), "manteve"),
    (re.compile(r"\breteu\b", re.IGNORECASE), "reteve"),
    (re.compile(r"\bobteu\b", re.IGNORECASE), "obteve"),
    (re.compile(r"\bdeteu\b", re.IGNORECASE), "deteve"),
    (re.compile(r"\bconteu\b", re.IGNORECASE), "conteve"),
    (re.compile(r"\bentreteu\b", re.IGNORECASE), "entreteve"),
    (re.compile(r"\bimpecilho\b", re.IGNORECASE), "empecilho"),
    (re.compile(r"\bcabelereiro\b", re.IGNORECASE), "cabeleireiro"),
    (re.compile(r"\bsombrancelha\b", re.IGNORECASE), "sobrancelha"),
    (re.compile(r"\bmortandela\b", re.IGNORECASE), "mortadela"),
    (re.compile(r"\bbicabornato\b", re.IGNORECASE), "bicarbonato"),
    (re.compile(r"\binterronper\b", re.IGNORECASE), "interromper"),
    (re.compile(r"\bincluzive\b", re.IGNORECASE), "inclusive"),
    (re.compile(r"\bperca\s+de\s+tempo\b", re.IGNORECASE), "perda de tempo"),
    (re.compile(r"\bem\s+baixo\b", re.IGNORECASE), "embaixo"),
    (re.compile(r"\bafim\s+de\b", re.IGNORECASE), "a fim de"),
    (re.compile(r"\batravez\b", re.IGNORECASE), "através"),
    (re.compile(r"\batrazado\b", re.IGNORECASE), "atrasado"),
    (re.compile(r"\bexcessão\b", re.IGNORECASE), "exceção"),
    (re.compile(r"\b(?:exessão|eceção)\b", re.IGNORECASE), "exceção"),
    (re.compile(r"\banciedade\b", re.IGNORECASE), "ansiedade"),
    (re.compile(r"\bconci[eê]ncia\b", re.IGNORECASE), "consciência"),
    (re.compile(r"\badolecente\b", re.IGNORECASE), "adolescente"),
    (re.compile(r"\bcompania\b", re.IGNORECASE), "companhia"),
    (re.compile(r"\bdesneces[s]?[áa]rio\b", re.IGNORECASE), "desnecessário"),
    (re.compile(r"\binpress[ãa]o\b", re.IGNORECASE), "impressão"),
    (re.compile(r"\bmau-humorado\b", re.IGNORECASE), "mal-humorado"),
    (re.compile(r"\bmau-educado\b", re.IGNORECASE), "mal-educado"),
    (re.compile(r"\bmau-estar\b", re.IGNORECASE), "mal-estar"),
    (re.compile(r"\bmal\s+humor\b", re.IGNORECASE), "mau humor"),
    (re.compile(r"\banalizar\b", re.IGNORECASE), "analisar"),
    (re.compile(r"\bparalizar\b", re.IGNORECASE), "paralisar"),
    (re.compile(r"\bpesquiza\b", re.IGNORECASE), "pesquisa"),
    (re.compile(r"\bquizer\b", re.IGNORECASE), "quiser"),
    (re.compile(r"\bvoce\b", re.IGNORECASE), "você"),
    (re.compile(r"\btambem\b", re.IGNORECASE), "também"),
    (re.compile(r"\bentao\b", re.IGNORECASE), "então"),
    (re.compile(r"\bporem\b", re.IGNORECASE), "porém"),
    (re.compile(r"\balem\b", re.IGNORECASE), "além"),
    (re.compile(r"\batras\b", re.IGNORECASE), "atrás"),
    (re.compile(r"\bninguem\b", re.IGNORECASE), "ninguém"),
    (re.compile(r"\balguem\b", re.IGNORECASE), "alguém"),
    (re.compile(r"\bnao\b", re.IGNORECASE), "não"),
    (re.compile(r"\bsao\b", re.IGNORECASE), "são"),
    (re.compile(r"\btalves\b", re.IGNORECASE), "talvez"),
    (re.compile(r"\bcoracao\b", re.IGNORECASE), "coração"),
    (re.compile(r"\bescuridao\b", re.IGNORECASE), "escuridão"),
    (re.compile(r"\bdirecao\b", re.IGNORECASE), "direção"),
    (re.compile(r"\batencao\b", re.IGNORECASE), "atenção"),
    (re.compile(r"\badvinhar\b", re.IGNORECASE), "adivinhar"),
    (re.compile(r"\bpertubar\b", re.IGNORECASE), "perturbar"),
    (re.compile(r"\bfrustado\b", re.IGNORECASE), "frustrado"),
    (re.compile(r"\banci[oô]s([oa]s?)\b", re.IGNORECASE), r"ansios\1"),
    (re.compile(r"\bprevil[eé]gio\b", re.IGNORECASE), "privilégio"),
    (re.compile(r"\bbeneficiente\b", re.IGNORECASE), "beneficente"),
    (re.compile(r"\badevogado\b", re.IGNORECASE), "advogado"),
    (re.compile(r"\bmendingo\b", re.IGNORECASE), "mendigo"),
    (re.compile(r"\baster[ií]stico\b", re.IGNORECASE), "asterisco"),
    (re.compile(r"\bmetereologia\b", re.IGNORECASE), "meteorologia"),
    (re.compile(r"\breinvindicar\b", re.IGNORECASE), "reivindicar"),
    (re.compile(r"\bsuperti[cç][aã]o\b", re.IGNORECASE), "superstição"),
    (re.compile(r"\bprazeroz([oa]s?)\b", re.IGNORECASE), r"prazeros\1"),
    (re.compile(r"\bgeito\b", re.IGNORECASE), "jeito"),
    (re.compile(r"\bch[ií]cara\b", re.IGNORECASE), "xícara"),
    (re.compile(r"\benchergar\b", re.IGNORECASE), "enxergar"),
    (re.compile(r"\bmecher\b", re.IGNORECASE), "mexer"),
    (re.compile(r"\bpuchar\b", re.IGNORECASE), "puxar"),
    (re.compile(r"\bfazem-se\s+sentir\b", re.IGNORECASE), "faz-se sentir"),
    (
        re.compile(
            r"\b(?:para|pra)\s+mim\s+(ver|fazer|pegar|abrir|olhar|entrar|sair|fugir|atacar|usar|"
            r"entender|falar|responder|dizer|seguir|tentar|encontrar|examinar|investigar|"
            r"atravessar|correr|escapar|lutar|ler|escrever|saber|pensar|decidir|escolher|"
            r"descobrir|lembrar|ajudar|proteger|salvar|sobreviver|descansar|dormir|comer|beber)\b",
            re.IGNORECASE,
        ),
        r"para eu \1",
    ),
)

_SAFE_PTBR_OUTSIDE_QUOTES_FIXES: Tuple[Rule, ...] = (
    (re.compile(r"\bum\s+outra\b", re.IGNORECASE), "uma outra"),
    (re.compile(r"\buma\s+outro\b", re.IGNORECASE), "um outro"),
    (re.compile(r"\balgum\s+coisa\b", re.IGNORECASE), "alguma coisa"),
    (re.compile(r"\bnenhum\s+coisa\b", re.IGNORECASE), "nenhuma coisa"),
    (re.compile(r"\btodo\s+a\b", re.IGNORECASE), "toda a"),
    (re.compile(r"\btoda\s+o\b", re.IGNORECASE), "todo o"),
    (
        re.compile(r"\baonde\s+(está|estava|estão|fica|ficam|permanece|mora|moram|vive|vivem|nasceu|trabalha|há|havia|existe|existem)\b", re.IGNORECASE),
        r"onde \1",
    ),
    # Crase proibida antes de infinitivo, pronome, expressões fixas ou palavras repetidas
    (
        re.compile(
            r"\bà\s+(fazer|ver|ir|ser|ter|dar|pegar|abrir|entrar|sair|olhar|correr|falar|dizer|partir|começar|tentar|"
            r"um|uma|ele|ela|eles|elas|você|vocês|mim|ti|nós|quem|todos|todas|algum|alguma|nenhum|nenhuma|cada|"
            r"partir\s+de|respeito\s+de|bordo|pé|cavalo|prazo)\b",
            re.IGNORECASE,
        ),
        r"a \1",
    ),
    (
        re.compile(r"\b(frente|cara|lado|gota|dia|passo)\s+à\s+\1\b", re.IGNORECASE),
        r"\1 a \1",
    ),
    (
        re.compile(
            r"\ba\s+(medida\s+que|beira\s+d[eao]|frente\s+d[eao]|espera\s+d[eao]|procura\s+d[eao]|vista\s+d[eao]|"
            r"força\s+d[eao]|base\s+d[eao]|custa\s+d[eao]|mercê\s+d[eao]|maneira\s+d[eao]|moda\s+d[eao])\b",
            re.IGNORECASE,
        ),
        r"à \1",
    ),
    (re.compile(r"\bas\s+(vezes|pressas|escuras|ocultas)\b", re.IGNORECASE), r"às \1"),
    (re.compile(r"\ba\s+toa\b", re.IGNORECASE), "à toa"),
    (
        re.compile(r"\b(olhou|virou|seguiu|dobrou|apontou)\s+a\s+(direita|esquerda)\b", re.IGNORECASE),
        r"\1 à \2",
    ),
    (
        re.compile(r"\b(olhou|apontou|chegou|voltou|dirigiu-se|graças|devido|referente|quanto)\s+a\s+(aquel[ea]s?|aquilo)\b", re.IGNORECASE),
        lambda m: f"{m.group(1)} à{m.group(2)[1:]}",
    ),
    (re.compile(r"\bpor\s+qu[eê]\s*([.?!])", re.IGNORECASE), r"por quê\1"),
    (
        re.compile(
            r"\b(dois|três|quatro|cinco|vários|muitos|poucos)\s+"
            r"(passo|olho|dedo|osso|dia|ano|mês|minuto|segundo|hora)\b",
            re.IGNORECASE,
        ),
        lambda m: f"{m.group(1)} {m.group(2)}es" if m.group(2).lower() == "mês" else f"{m.group(1)} {m.group(2)}s",
    ),
    (re.compile(r"\bvocê\s+vão\b", re.IGNORECASE), "você vai"),
    (re.compile(r"\bvocê\s+estão\b", re.IGNORECASE), "você está"),
    (re.compile(r"\bvocê\s+foram\b", re.IGNORECASE), "você foi"),
    (re.compile(r"\bvocê\s+fazem\b", re.IGNORECASE), "você faz"),
    (re.compile(r"\b(eles|elas)\s+vai\b", re.IGNORECASE), r"\1 vão"),
    (re.compile(r"\b(eles|elas)\s+está\b", re.IGNORECASE), r"\1 estão"),
    (re.compile(r"\b(eles|elas)\s+estava\b", re.IGNORECASE), r"\1 estavam"),
    (
        re.compile(r"\bfazem\s+(\d+|dois|duas|três|quatro|cinco|muitos|vários|alguns)\s+(dias?|horas?|anos?|minutos?|semanas?|meses?)\b", re.IGNORECASE),
        lambda m: _match_case(m.group(0), f"faz {m.group(1)} {m.group(2)}"),
    ),
    (
        re.compile(r"\bhaviam\s+(muitos|muitas|vários|várias|alguns|algumas|dois|duas|três|poucos|poucas)\b", re.IGNORECASE),
        lambda m: _match_case(m.group(0), f"havia {m.group(1)}"),
    ),
    (re.compile(r"\ba\s+(muito|pouco)\s+tempo\b", re.IGNORECASE), lambda m: _match_case(m.group(0), f"há {m.group(1)} tempo")),
    (re.compile(r"\bdaqui\s+há\s+(pouco|alguns|algumas|dois|duas|três)\b", re.IGNORECASE), r"daqui a \1"),
    (re.compile(r"\bmenas\b", re.IGNORECASE), "menos"),
    (re.compile(r"\bseje\b", re.IGNORECASE), "seja"),
    (re.compile(r"\besteje\b", re.IGNORECASE), "esteja"),
    (re.compile(r"\bmas\s+porém\b", re.IGNORECASE), "mas"),
    (re.compile(r"\bmais\s+grande\b", re.IGNORECASE), "maior"),
    (re.compile(r"\bmais\s+pequeno\b", re.IGNORECASE), "menor"),
    (re.compile(r"\bmais\s+bom\b", re.IGNORECASE), "melhor"),
    (re.compile(r"\bmais\s+mau\b", re.IGNORECASE), "pior"),
    (re.compile(r"\bhouveram\s+(muitos|muitas|vários|várias|alguns|algumas|problemas|mortes|feridos)\b", re.IGNORECASE), r"houve \1"),
    (
        re.compile(r"\bhaverão\s+(muitos|muitas|vários|várias|alguns|algumas|problemas|mudanças|consequências)\b", re.IGNORECASE),
        lambda m: _match_case(m.group(0), f"haverá {m.group(1)}"),
    ),
    (
        re.compile(r"\b(devem|podem|vão)\s+haver\b", re.IGNORECASE),
        lambda m: _match_case(
            m.group(0),
            {"devem": "deve", "podem": "pode", "vão": "vai"}[m.group(1).lower()] + " haver",
        ),
    ),
    (
        re.compile(r"\bvão\s+fazer\s+(\d+|dois|duas|três|quatro|cinco|muitos|vários)\s+(dias?|horas?|anos?|meses?|semanas?)\b", re.IGNORECASE),
        lambda m: _match_case(m.group(0), f"vai fazer {m.group(1)} {m.group(2)}"),
    ),
    (re.compile(r"\ba\s+gente\s+vamos\b", re.IGNORECASE), "a gente vai"),
    (re.compile(r"\ba\s+gente\s+somos\b", re.IGNORECASE), "a gente é"),
    (re.compile(r"\bpor\s+causa\s+que\b", re.IGNORECASE), "porque"),
    (re.compile(r"\bapesar\s+que\b", re.IGNORECASE), "apesar de que"),
    (re.compile(r"\b(para|por)\s+traz\b", re.IGNORECASE), r"\1 trás"),
    (re.compile(r"\bem\s+via\s+de\b", re.IGNORECASE), "em vias de"),
    (
        re.compile(r"\bexiste\s+(muitos|muitas|vários|várias|alguns|algumas|dois|duas|três|poucos|poucas)\b", re.IGNORECASE),
        lambda m: _match_case(m.group(0), f"existem {m.group(1)}"),
    ),
    (
        re.compile(r"\b(basta|falta)\s+(alguns|algumas|poucos|poucas|muitos|muitas|dois|duas|três)\b", re.IGNORECASE),
        lambda m: _match_case(m.group(0), f"{m.group(1).lower()}m {m.group(2)}"),
    ),
    (re.compile(r"\b(ele|ela|você)\s+trás\b", re.IGNORECASE), r"\1 traz"),
    (re.compile(r"\bmeio-dia\s+e\s+meio\b", re.IGNORECASE), "meio-dia e meia"),
    (re.compile(r"\btratam-se\s+de\b", re.IGNORECASE), "trata-se de"),
    (re.compile(r"\bse\s+tratam\s+de\b", re.IGNORECASE), "se trata de"),
    (re.compile(r"\bfazem\s+muito\s+tempo\b", re.IGNORECASE), "faz muito tempo"),
    (
        re.compile(r"\bmeia\s+(cansada|triste|nervosa|aberta|fechada|confusa|assustada|perdida|tonta|escura|vazia|cheia)\b", re.IGNORECASE),
        r"meio \1",
    ),
    (
        re.compile(r"\b(há|faz)\s+(\d+|muito\s+tempo|pouco\s+tempo|dois|duas|três|quatro|cinco|vários|várias|alguns|algumas)\s+(dias|anos|meses|semanas|horas|minutos)?\s*atrás\b", re.IGNORECASE),
        lambda m: _match_case(
            m.group(0),
            f"{m.group(1).lower()} {m.group(2)}" + (f" {m.group(3)}" if m.group(3) else ""),
        ),
    ),
    (re.compile(r"\bsubir\s+para\s+cima\b", re.IGNORECASE), "subir"),
    (re.compile(r"\bdescer\s+para\s+baixo\b", re.IGNORECASE), "descer"),
    (re.compile(r"\bentrar\s+para\s+dentro\b", re.IGNORECASE), "entrar"),
    (re.compile(r"\bsair\s+para\s+fora\b", re.IGNORECASE), "sair"),
    (re.compile(r"\bcujo\s+o\b", re.IGNORECASE), "cujo"),
    (re.compile(r"\bcuja\s+a\b", re.IGNORECASE), "cuja"),
    (re.compile(r"\bcujos\s+os\b", re.IGNORECASE), "cujos"),
    (re.compile(r"\bcujas\s+as\b", re.IGNORECASE), "cujas"),
)

_EN_PAST_TO_BASE: Dict[str, str] = {
    "saw": "see",
    "went": "go",
    "took": "take",
    "gave": "give",
    "made": "make",
    "came": "come",
    "knew": "know",
    "found": "find",
    "stood": "stand",
    "fell": "fall",
    "held": "hold",
    "kept": "keep",
    "left": "leave",
    "struck": "strike",
    "ran": "run",
}

_SAFE_EN_WORD_FIXES: Tuple[Rule, ...] = (
    (re.compile(r"\b(the|a|an|to|in|on|at|of|and|with|for)\s+\1\b", re.IGNORECASE), r"\1"),
    (
        re.compile(
            r"\ba\s+(ancient|iron|emerald|obsidian|old|empty|open|echo|"
            r"alley|ash|arm|eye|ear|edge|entrance|exit|amber|ivory|oak|oil|hour|honest|honor|heir)\b",
            re.IGNORECASE,
        ),
        r"an \1",
    ),
    (re.compile(r"\b(everythings|somethings|anythings|nothings)\b", re.IGNORECASE), lambda m: m.group(1)[:-1]),
    (
        re.compile(
            r"\ban\s+(stone|door|man|forest|corridor|clearing|path|room|coin|table|wall|"
            r"shadow|candle|mug|key|lock|gate|road|wolf|university|user|unique|uniform|union)\b",
            re.IGNORECASE,
        ),
        r"a \1",
    ),
    (
        re.compile(r"\btheir\s+(is|are|was|were)\b", re.IGNORECASE),
        lambda m: _match_case(m.group(0), f"there {m.group(1).lower()}"),
    ),
    (re.compile(r"\binspite\s+of\b", re.IGNORECASE), "in spite of"),
    (re.compile(r"\beverytime\b", re.IGNORECASE), "every time"),
    (re.compile(r"\bthankyou\b", re.IGNORECASE), "thank you"),
    (re.compile(r"\b(for|in|after)\s+awhile\b", re.IGNORECASE), r"\1 a while"),
    (re.compile(r"\ball\s+of\s+the\s+sudden\b", re.IGNORECASE), "all of a sudden"),
    (re.compile(r"\bper\s+say\b", re.IGNORECASE), "per se"),
    (re.compile(r"\bect\.", re.IGNORECASE), "etc."),
    (re.compile(r"\bsupposably\b", re.IGNORECASE), "supposedly"),
    (re.compile(r"\b(you)\s+(sees|walks|hears|feels|opens|grabs)\b", re.IGNORECASE), lambda m: m.group(1) + " " + m.group(2)[:-1]),
    (re.compile(r"\b(he|she|it)\s+(say|look|walk|open|hold)\b", re.IGNORECASE), lambda m: m.group(1) + " " + m.group(2) + "s"),
    (re.compile(r"\b(could|would|should|must|might|couldn't|wouldn't|shouldn't)\s+of\b", re.IGNORECASE), r"\1 have"),
    (re.compile(r"\b(doesn't|don't|didn't)\s+(has|had)\b", re.IGNORECASE), r"\1 have"),
    (re.compile(r"\b(you|they|we)\s+was\b", re.IGNORECASE), r"\1 were"),
    (re.compile(r"\bthere\s+is\s+(two|three|four|five|several|many|multiple)\b", re.IGNORECASE), r"there are \1"),
    (re.compile(r"\bthere\s+are\s+(a|an)\s+", re.IGNORECASE), r"there is \1 "),
    (re.compile(r"\b(he|she|it)\s+don't\b", re.IGNORECASE), r"\1 doesn't"),
    (re.compile(r"\b(you|they|we)\s+doesn't\b", re.IGNORECASE), r"\1 don't"),
    (re.compile(r"\bmuch\s+(trees|steps|keys|coins|people|items)\b", re.IGNORECASE), r"many \1"),
    (re.compile(r"\balot\b", re.IGNORECASE), "a lot"),
    (re.compile(r"\buntill\b", re.IGNORECASE), "until"),
    (re.compile(r"\bseperate\b", re.IGNORECASE), "separate"),
    (re.compile(r"\boccured\b", re.IGNORECASE), "occurred"),
    (re.compile(r"\brecieve\b", re.IGNORECASE), "receive"),
    (re.compile(r"\bit's\s+own\b", re.IGNORECASE), "its own"),
    (
        re.compile(r"\bits\s+(raining|snowing|getting|growing|impossible|clear|obvious|dark|cold|quiet)\b", re.IGNORECASE),
        r"it's \1",
    ),
    (re.compile(r"\bmore\s+(better|faster|louder|stronger|darker|colder|easier|harder|simpler|deeper|taller|shorter)\b", re.IGNORECASE), r"\1"),
    (re.compile(r"\b(could|would|should|must|might)\s+had\b", re.IGNORECASE), r"\1 have"),
    (re.compile(r"\bloose\s+(sight|control|hope|track|touch|patience|focus|sleep|money|time)\b", re.IGNORECASE), r"lose \1"),
    (re.compile(r"\bmost\s+best\b", re.IGNORECASE), "best"),
    (re.compile(r"\ba\s+few\s+(water|air|light|time|gold|dust|oil)\b", re.IGNORECASE), r"a little \1"),
    (re.compile(r"\bloose\s+(your|his|her|their)\s+(balance|grip|footing|way)\b", re.IGNORECASE), r"lose \1 \2"),
    (re.compile(r"\b(take\s+a\s+deep|catch\s+your|out\s+of)\s+breathe\b", re.IGNORECASE), r"\1 breath"),
    (re.compile(r"\b(better|faster|louder|stronger|darker|colder|more|less)\s+then\b", re.IGNORECASE), r"\1 than"),
    (re.compile(r"\b(is|are|was|were)\s+suppose\s+to\b", re.IGNORECASE), r"\1 supposed to"),
    (re.compile(r"\birregardless\b", re.IGNORECASE), "regardless"),
    (re.compile(r"\beachother\b", re.IGNORECASE), "each other"),
    (re.compile(r"\bon\s+accident\b", re.IGNORECASE), "by accident"),
    (re.compile(r"\bfor\s+all\s+intensive\s+purposes\b", re.IGNORECASE), "for all intents and purposes"),
    (re.compile(r"\bhisself\b", re.IGNORECASE), "himself"),
    (re.compile(r"\btheirselves\b", re.IGNORECASE), "themselves"),
    (re.compile(r"\b(between|for|with|to|from)\s+you\s+and\s+I\b", re.IGNORECASE), r"\1 you and me"),
    (re.compile(r"\bhad\s+ought\s+to\b", re.IGNORECASE), "ought to"),
    (re.compile(r"\boff\s+of\s+(the|a|an|that|this|his|her|your)\b", re.IGNORECASE), r"off \1"),
    (re.compile(r"\bbeleive\b", re.IGNORECASE), "believe"),
    (re.compile(r"\bdefinately\b", re.IGNORECASE), "definitely"),
    (re.compile(r"\bwich\b", re.IGNORECASE), "which"),
    (re.compile(r"\bteh\b", re.IGNORECASE), "the"),
    (re.compile(r"\bbecuase\b", re.IGNORECASE), "because"),
    (re.compile(r"\bthier\b", re.IGNORECASE), "their"),
    (re.compile(r"\benviroment\b", re.IGNORECASE), "environment"),
    (re.compile(r"\bthere's\s+(two|three|four|five|many|several)\b", re.IGNORECASE), r"there are \1"),
    (re.compile(r"\bI\s+(?:is|are)\b"), "I am"),
    (re.compile(r"\bI\s+has\b"), "I have"),
    (re.compile(r"\b(does|do|did)\s+not\s+(?:has|had)\b", re.IGNORECASE), r"\1 not have"),
    (re.compile(r"\banyways\b", re.IGNORECASE), lambda m: _match_case(m.group(0), "anyway")),
    (re.compile(r"\bbegining\b", re.IGNORECASE), "beginning"),
    (re.compile(r"\bexistance\b", re.IGNORECASE), "existence"),
    (re.compile(r"\bimmediatly\b", re.IGNORECASE), "immediately"),
    (re.compile(r"\bneccessary\b", re.IGNORECASE), "necessary"),
    (re.compile(r"\binfront\b", re.IGNORECASE), "in front"),
    (re.compile(r"\baswell\b", re.IGNORECASE), "as well"),
    (re.compile(r"\beventhough\b", re.IGNORECASE), "even though"),
    (re.compile(r"\batleast\b", re.IGNORECASE), "at least"),
    (re.compile(r"\binfact\b", re.IGNORECASE), "in fact"),
    (re.compile(r"\bnoone\b", re.IGNORECASE), "no one"),
    (re.compile(r"\bwierd\b", re.IGNORECASE), "weird"),
    (re.compile(r"\bfreind\b", re.IGNORECASE), "friend"),
    (re.compile(r"\baccross\b", re.IGNORECASE), "across"),
    (re.compile(r"\btommor?ow\b", re.IGNORECASE), "tomorrow"),
    (re.compile(r"\bcomming\b", re.IGNORECASE), "coming"),
    (re.compile(r"\bruning\b", re.IGNORECASE), "running"),
    (re.compile(r"\bstoped\b", re.IGNORECASE), "stopped"),
    (re.compile(r"\boccuring\b", re.IGNORECASE), "occurring"),
    (re.compile(r"\brefered\b", re.IGNORECASE), "referred"),
    (re.compile(r"\bprefered\b", re.IGNORECASE), "preferred"),
    (re.compile(r"\bdissapear\b", re.IGNORECASE), "disappear"),
    (re.compile(r"\bdissapoint\b", re.IGNORECASE), "disappoint"),
    (re.compile(r"\bembarass\b", re.IGNORECASE), "embarrass"),
    (re.compile(r"\bgrammer\b", re.IGNORECASE), "grammar"),
    (re.compile(r"\btruely\b", re.IGNORECASE), "truly"),
    (re.compile(r"\barguement\b", re.IGNORECASE), "argument"),
    (re.compile(r"\bincredable\b", re.IGNORECASE), "incredible"),
    (re.compile(r"\bnever\s+the\s+less\b", re.IGNORECASE), "nevertheless"),
    (re.compile(r"\bourself\b", re.IGNORECASE), "ourselves"),
    (re.compile(r"\btheirself\b", re.IGNORECASE), "themselves"),
    (re.compile(r"\bdidnt\b", re.IGNORECASE), "didn't"),
    (re.compile(r"\bdoesnt\b", re.IGNORECASE), "doesn't"),
    (re.compile(r"\bdont\b", re.IGNORECASE), "don't"),
    (re.compile(r"\bcant\b", re.IGNORECASE), "can't"),
    (re.compile(r"\bwont\b", re.IGNORECASE), "won't"),
    (re.compile(r"\bisnt\b", re.IGNORECASE), "isn't"),
    (re.compile(r"\barent\b", re.IGNORECASE), "aren't"),
    (re.compile(r"\bwasnt\b", re.IGNORECASE), "wasn't"),
    (re.compile(r"\bwerent\b", re.IGNORECASE), "weren't"),
    (re.compile(r"\bwouldnt\b", re.IGNORECASE), "wouldn't"),
    (re.compile(r"\bcouldnt\b", re.IGNORECASE), "couldn't"),
    (re.compile(r"\bshouldnt\b", re.IGNORECASE), "shouldn't"),
    (re.compile(r"\bhavent\b", re.IGNORECASE), "haven't"),
    (re.compile(r"\bhasnt\b", re.IGNORECASE), "hasn't"),
    (re.compile(r"\bhadnt\b", re.IGNORECASE), "hadn't"),
    (
        re.compile(
            r"\bi\s+(am|was|have|had|will|would|can|could|do|did|don't|didn't|think|know|see|hear|feel|need|want|must|should)\b"
        ),
        r"I \1",
    ),
    (re.compile(r"\b(everyone|everybody|someone|somebody|anyone|anybody|nobody|no one)\s+don't\b", re.IGNORECASE), r"\1 doesn't"),
    (
        re.compile(
            r"\byour\s+(standing|holding|looking|bleeding|walking|running|welcome|safe|trapped|injured|wounded)\b",
            re.IGNORECASE,
        ),
        r"you're \1",
    ),
    (
        re.compile(
            r"\b(did|didn't|does|doesn't|do|don't|can|can't|could|couldn't|would|wouldn't|will|won't)\s+"
            r"(saw|went|took|gave|made|came|knew|found|stood|fell|held|kept|left|struck|ran)\b",
            re.IGNORECASE,
        ),
        lambda m: f"{m.group(1)} {_EN_PAST_TO_BASE.get(m.group(2).lower(), m.group(2))}",
    ),
)

_DUP_BIGRAM_RE = re.compile(
    r"\b([a-záàâãéêíóôõúç]{2,}\s+[a-záàâãéêíóôõúç]{2,})\s+\1\b",
    re.IGNORECASE,
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,;:])")
_SPACE_BEFORE_EXCL_Q_RE = re.compile(r"\s+([!?])")
_MISSING_SPACE_AFTER_COMMA_RE = re.compile(r"([,;])([A-Za-zÀ-Úà-ú])")
_DUP_COMMA_RE = re.compile(r"(?:,\s*){2,}")
_DOUBLE_DOT_RE = re.compile(r"(?<!\.)\.\.(?!\.)")
_DOT_COMMA_COLLISION_RE = re.compile(r"(?:,\s*\.|\.\s*,)")
_SPACE_BEFORE_DOT_RE = re.compile(r"\s+\.(?!\.)")
_MISSING_SPACE_AFTER_SENTENCE_RE = re.compile(r"(?<!\.)([.!?])([A-ZÀ-Ú])")
_ENCLISIS_SPACE_RE = re.compile(
    r"\b([a-záàâãéêíóôõúç]+)\s+-(se|me|te|lhe|lhes|nos|vos|lho|lha|lhos|lhas|o|a|os|as)\b",
    re.IGNORECASE,
)
_DUP_EXCL_Q_RE = re.compile(r"([!?])\1+")
_LONG_ELLIPSIS_RE = re.compile(r"\.{4,}")
_ELLIPSIS_SPACE_RE = re.compile(r"\.\.\.([A-ZÀ-Úa-záàâãéêíóôõúç])")
_SPACE_BEFORE_CLOSE_PAREN_RE = re.compile(r"\s+([)\]])")
_SPACE_AFTER_OPEN_PAREN_RE = re.compile(r"([(\[])\s+")
_COLON_BEFORE_QUOTE_RE = re.compile(r'(:)(["“])')
_QUOTE_INNER_SPACES_RE = re.compile(r'"\s+([^"]+?)\s+"')
_SENTENCE_CAP_RE = re.compile(r"(?<!\.\.)([.!?]\s+)([a-záàâãéêíóôõúç])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_TRAILING_NL_SPACE_RE = re.compile(r"[ \t]+\n")
_LEADING_NL_SPACE_RE = re.compile(r"\n[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TECH_SPAN_RE = re.compile(
    r"(```[\s\S]*?```|`[^`\n]+`|https?://[^\s<>()\"']+|www\.[^\s<>()\"']+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)
_EM_DASH_DIALOG_RE = re.compile(r"(^|\n)—\s*")
_DUP_FUNC_WORD_RE = re.compile(
    r"\b(o|a|os|as|um|uma|uns|umas|de|da|do|das|dos|em|na|no|nas|nos|que|e|se|com|por|para|ao|à)\s+\1\b",
    re.IGNORECASE,
)


def _match_case(source: str, replacement: str) -> str:
    if not source or not replacement:
        return replacement
    if source.isupper():
        return replacement.upper()
    if source[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def apply_outside_quotes(text: str, fn: Callable[[str], str]) -> str:
    """Aplica transformação apenas fora de trechos entre aspas diretas."""
    parts = re.split(r'("[^"]*"|“[^”]*”)', text)
    for idx in range(0, len(parts), 2):
        parts[idx] = fn(parts[idx])
    return "".join(parts)


def mask_protected_names(text: str, names: Iterable[str]) -> Tuple[str, Dict[str, str]]:
    """Substitui nomes próprios/entidades por marcadores temporários antes das regras."""
    placeholders: Dict[str, str] = {}
    out = text
    unique_names = {str(n).strip() for n in names if str(n).strip()}
    for idx, pname in enumerate(sorted(unique_names, key=len, reverse=True)):
        token = f"__PROT_{idx}__"
        if pname in out:
            placeholders[token] = pname
            out = out.replace(pname, token)
    return out, placeholders


def mask_technical_spans(text: str) -> Tuple[str, Dict[str, str]]:
    """Protege blocos de código, inline code e URLs contra regras gramaticais."""
    placeholders: Dict[str, str] = {}
    counter = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal counter
        token = f"__TECH_{counter}__"
        counter += 1
        placeholders[token] = match.group(0)
        return token

    return _TECH_SPAN_RE.sub(_repl, text), placeholders


def unmask_protected_names(text: str, placeholders: Dict[str, str]) -> str:
    """Restaura os nomes próprios/entidades previamente mascarados."""
    out = text
    for token, pname in placeholders.items():
        out = out.replace(token, pname)
    return out


def _apply_rules(text: str, rules: Sequence[Rule]) -> str:
    out = text
    for pattern, repl in rules:
        if callable(repl):
            out = pattern.sub(repl, out)
        elif "\\" in repl:
            out = pattern.sub(repl, out)
        else:
            out = pattern.sub(lambda m, r=repl: _match_case(m.group(0), r), out)
    return out


def _cleanup_punctuation(text: str, *, fix_enclisis: bool) -> str:
    out = _DUP_COMMA_RE.sub(", ", text)
    out = _DOT_COMMA_COLLISION_RE.sub(".", out)
    out = _LONG_ELLIPSIS_RE.sub("...", out)
    out = _DOUBLE_DOT_RE.sub(".", out)
    out = _DUP_EXCL_Q_RE.sub(r"\1", out)
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    out = _SPACE_BEFORE_EXCL_Q_RE.sub(r"\1", out)
    out = _SPACE_BEFORE_DOT_RE.sub(".", out)
    out = _SPACE_BEFORE_CLOSE_PAREN_RE.sub(r"\1", out)
    out = _SPACE_AFTER_OPEN_PAREN_RE.sub(r"\1", out)
    out = _MISSING_SPACE_AFTER_COMMA_RE.sub(r"\1 \2", out)
    out = _MISSING_SPACE_AFTER_SENTENCE_RE.sub(r"\1 \2", out)
    out = _ELLIPSIS_SPACE_RE.sub(r"... \1", out)
    if fix_enclisis:
        out = _ENCLISIS_SPACE_RE.sub(r"\1-\2", out)
    out = _EM_DASH_DIALOG_RE.sub(r"\1— ", out)
    out = _COLON_BEFORE_QUOTE_RE.sub(r"\1 \2", out)
    out = _QUOTE_INNER_SPACES_RE.sub(r'"\1"', out)
    out = _SENTENCE_CAP_RE.sub(lambda m: m.group(1) + m.group(2).upper(), out)
    out = _MULTI_SPACE_RE.sub(" ", out)
    out = _TRAILING_NL_SPACE_RE.sub("\n", out)
    out = _LEADING_NL_SPACE_RE.sub("\n", out)
    out = _MULTI_NEWLINE_RE.sub("\n\n", out)
    return out.strip()


class TextFixer:
    """Corretor determinístico configurável e extensível com regras de domínio."""

    def __init__(
        self,
        *,
        extra_ptbr_word_fixes: Sequence[Rule] = (),
        extra_ptbr_outside_quotes_fixes: Sequence[Rule] = (),
        extra_en_word_fixes: Sequence[Rule] = (),
        ptbr_plural_nouns: Sequence[str] = (),
        en_plural_nouns: Sequence[str] = (),
        enable_optional_nlp: bool = True,
        protect_code_and_urls: bool = True,
        gector_local_dir_resolver: Optional[Callable[[str], Path]] = None,
    ) -> None:
        self.extra_ptbr_word_fixes = tuple(extra_ptbr_word_fixes)
        self.extra_en_word_fixes = tuple(extra_en_word_fixes)
        self.enable_optional_nlp = enable_optional_nlp
        self.protect_code_and_urls = protect_code_and_urls
        self.gector_local_dir_resolver = gector_local_dir_resolver

        ptbr_outside = list(extra_ptbr_outside_quotes_fixes)
        if ptbr_plural_nouns:
            joined = "|".join(re.escape(n) for n in ptbr_plural_nouns if n)
            if joined:
                ptbr_outside.append(
                    (
                        re.compile(
                            rf"\b(dois|três|quatro|cinco|vários|muitos|poucos)\s+({joined})\b",
                            re.IGNORECASE,
                        ),
                        r"\1 \2s",
                    )
                )
        self.extra_ptbr_outside_quotes_fixes = tuple(ptbr_outside)

        en_extra = list(extra_en_word_fixes)
        if en_plural_nouns:
            joined_en = "|".join(re.escape(n) for n in en_plural_nouns if n)
            if joined_en:
                en_extra.append(
                    (
                        re.compile(rf"\bmuch\s+({joined_en})\b", re.IGNORECASE),
                        r"many \1",
                    )
                )
        self.extra_en_word_fixes = tuple(en_extra)

    def fix_ptbr(
        self,
        text: str,
        *,
        protected_names: Optional[Set[str]] = None,
    ) -> str:
        """Corrige erros objetivos de ortografia/sintaxe PT-BR sem reescrever a prosa."""
        if not text:
            return text
        names = set(protected_names or set())
        tech_placeholders: Dict[str, str] = {}
        out = text
        if self.protect_code_and_urls:
            out, tech_placeholders = mask_technical_spans(out)
        out, placeholders = mask_protected_names(out, names)
        out = _apply_rules(out, _SAFE_PTBR_WORD_FIXES + self.extra_ptbr_word_fixes)

        outside_rules = _SAFE_PTBR_OUTSIDE_QUOTES_FIXES + self.extra_ptbr_outside_quotes_fixes

        def _fix_narrative(seg: str) -> str:
            seg = _apply_rules(seg, outside_rules)
            return _DUP_BIGRAM_RE.sub(lambda m: m.group(1), seg)

        out = apply_outside_quotes(out, _fix_narrative)
        out = _DUP_FUNC_WORD_RE.sub(lambda m: m.group(1), out)
        out = _cleanup_punctuation(out, fix_enclisis=True)
        out = unmask_protected_names(out, placeholders)
        if tech_placeholders:
            out = unmask_protected_names(out, tech_placeholders)

        if self.enable_optional_nlp:
            repo_id = "proofbird/gector-bert-pt-br"
            local_dir = self.gector_local_dir_resolver(repo_id) if self.gector_local_dir_resolver else None
            out = apply_gector_with_protected(
                out,
                names,
                repo_id=repo_id,
                env_var="TEXTINT_USE_GECTOR_PT",
                apply_outside_quotes_fn=apply_outside_quotes,
                local_dir=local_dir,
            )
            out = apply_optional_languagetool(out, names)
        return out

    def fix_en(
        self,
        text: str,
        *,
        protected_names: Optional[Set[str]] = None,
    ) -> str:
        """Corrige deslizes objetivos de inglês sem reescrever a prosa."""
        if not text:
            return text
        names = set(protected_names or set())
        tech_placeholders: Dict[str, str] = {}
        out = text
        if self.protect_code_and_urls:
            out, tech_placeholders = mask_technical_spans(out)
        out, placeholders = mask_protected_names(out, names)
        out = _apply_rules(out, _SAFE_EN_WORD_FIXES + self.extra_en_word_fixes)
        out = apply_outside_quotes(out, lambda seg: _DUP_BIGRAM_RE.sub(lambda m: m.group(1), seg))
        out = _cleanup_punctuation(out, fix_enclisis=False)
        out = unmask_protected_names(out, placeholders)
        if tech_placeholders:
            out = unmask_protected_names(out, tech_placeholders)

        if self.enable_optional_nlp:
            repo_id = "proofbird/gector-bert-en"
            local_dir = self.gector_local_dir_resolver(repo_id) if self.gector_local_dir_resolver else None
            out = apply_gector_with_protected(
                out,
                names,
                repo_id=repo_id,
                env_var="TEXTINT_USE_GECTOR_EN",
                apply_outside_quotes_fn=apply_outside_quotes,
                local_dir=local_dir,
            )
        return out

    def fix_with_report(
        self,
        text: str,
        *,
        language: str = "pt-BR",
        protected_names: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """Executa a correção e retorna um dicionário com o texto e flag de alteração."""
        if not text:
            return {"text": text, "changed": False}
        if str(language or "").lower().startswith("en"):
            fixed = self.fix_en(text, protected_names=protected_names)
        else:
            fixed = self.fix_ptbr(text, protected_names=protected_names)
        return {"text": fixed, "changed": fixed != text}


_DEFAULT_FIXER = TextFixer()


def fix_ptbr(text: str, *, protected_names: Optional[Set[str]] = None) -> str:
    return _DEFAULT_FIXER.fix_ptbr(text, protected_names=protected_names)


def fix_en(text: str, *, protected_names: Optional[Set[str]] = None) -> str:
    return _DEFAULT_FIXER.fix_en(text, protected_names=protected_names)


def fix_with_report(
    text: str,
    *,
    language: str = "pt-BR",
    protected_names: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    return _DEFAULT_FIXER.fix_with_report(text, language=language, protected_names=protected_names)
