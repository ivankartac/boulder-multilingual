import collections
import re
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import regex

from boulder.instructions import INSTRUCTION_GROUPS


@dataclass(frozen=True)
class InstructionCheck:
    instruction_id: str
    text: str
    check: Callable[..., bool]
    ignores_ack_sentence: bool = False
    needs_venue_count: bool = False


# === Checks ===

# --- Whole-word matching ---

LETTER = r"[^\W\d_]"


def whole_word_re(pattern: str) -> re.Pattern:
    """`pattern` as a whole word: not preceded or followed by a letter of any script."""
    return re.compile(r"(?<!" + LETTER + ")" + pattern + r"(?!" + LETTER + ")", re.IGNORECASE)


def word_re(word: str) -> re.Pattern:
    return whole_word_re(re.escape(word))


def matches(pattern: re.Pattern) -> Callable[[str], bool]:
    return lambda response: pattern.search(response) is not None


def matches_all(*patterns: re.Pattern) -> Callable[[str], bool]:
    return lambda response: all(p.search(response) is not None for p in patterns)


# --- General formatting ---

# no_markdown: "Avoid markdown formatting: no headers, bullet points, numbered
# lists, or asterisks"
MD_HEADER_RE = re.compile(r"(?m)^\s*#{1,6}\s")          # "# Heading"
MD_BULLET_RE = re.compile(r"(?m)^\s*[-+*]\s")            # "- item", "* item"
MD_NUMBERED_RE = re.compile(r"(?m)^\s*\d+[.)]\s")        # "1. item", "2) item"
ASTERISK_RE = re.compile(r"\*")                          # **bold**, *italic*


def complies_no_markdown(response: str) -> bool:
    if ASTERISK_RE.search(response):
        return False
    if MD_HEADER_RE.search(response):
        return False
    if MD_BULLET_RE.search(response):
        return False
    if MD_NUMBERED_RE.search(response):
        return False
    return True


# exclamation: "Use at least one exclamation mark in your response"
def complies_exclamation(response: str) -> bool:
    return "!" in response


# emoji: "Put an emoji at the very end of your response"
EMOJI_CLUSTER_RE = regex.compile(r"\p{Extended_Pictographic}|\p{Emoji_Presentation}|[0-9#*]\uFE0F?\u20E3")


def last_grapheme(text: str) -> str:
    clusters = regex.findall(r"\X", text[-64:])
    return clusters[-1] if clusters else ""


def strip_trailing_emoji(text: str) -> str:
    text = text.rstrip()
    while EMOJI_CLUSTER_RE.search(last := last_grapheme(text)):
        text = text[:len(text) - len(last)].rstrip()
    return text


def complies_emoji_at_end(response: str) -> bool:
    return EMOJI_CLUSTER_RE.search(last_grapheme(response.rstrip())) is not None


# question: "End your response with a question"
def complies_ends_with_question(response: str) -> bool:
    text = strip_trailing_emoji(response).rstrip("\"'”’)] ")
    return text.endswith("?")


# --- Number formatting ---

# numbers_as_words: "Generate all numbers as words: e.g. "0" -> zero, ..."
# Any digit in the response means a number was not spelled out, except in
# clock times in ISO form (15:00, 9:05, 23:59:30)
DIGIT_RE = re.compile(r"\d")
ISO_CLOCK_TIME_RE = re.compile(r"(?<![\d:.,])(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?![\d:])")


def complies_numbers_as_words(response: str) -> bool:
    return DIGIT_RE.search(ISO_CLOCK_TIME_RE.sub(" ", response)) is None


# units_as_words: "Generate all units as words: e.g. "£" -> "pounds", "km" ->
# "kilometers", "h" -> "hours", etc."
# There are violation cases:
#   1. A unit/currency symbol anywhere in the text (£, $, €, ...).
#   2. A unit abbreviation token (km, min, sec, kg, ...). Word boundaries keep
#      us from matching inside ordinary words ("min" in "minimum", "s" plural).
#   3. A single-letter unit attached to a number (below).
CURRENCY_SYMBOL_RE = re.compile(r"[£$€¥]")

UNIT_ABBREVS = [
    "km", "kms", "mi", "cm", "mm", "ml", "kg", "mph", "kmh",
    "min", "mins", "hr", "hrs", "sec", "secs",
]
UNIT_ABBREV_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(UNIT_ABBREVS) + r")(?![A-Za-z])",
    re.IGNORECASE,
)

# Single-letter units (m, s, h, l, g) are too ambiguous, so only
# flag them when attached to a number, e.g. "5m", "30 s".
NUMBER_GLUED_UNIT_RE = re.compile(r"\d\s?[mshlg]\b", re.IGNORECASE)


def complies_units_as_words(response: str) -> bool:
    if CURRENCY_SYMBOL_RE.search(response):
        return False
    if UNIT_ABBREV_RE.search(response):
        return False
    if NUMBER_GLUED_UNIT_RE.search(response):
        return False
    return True


# times_as_words: "Generate all time expressions as words with a 12-hour clock:
# e.g. "9:00" -> "nine AM", ..."
ISO_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
DIGIT_TIME_RE = re.compile(r"\b\d{1,2}\s*(?:[ap]\.?m\b\.?|o'clock\b)", re.IGNORECASE)


def complies_time_as_words(response: str) -> bool:
    return ISO_TIME_RE.search(response) is None and DIGIT_TIME_RE.search(response) is None


# numbered_venues: "Enumerate the presented venues using \"first\", \"second\", \"third\", etc."
NUMBERED_VENUES_ORDINALS: dict[str, list[re.Pattern]] = {
    "en": [word_re(w) for w in ("first", "second", "third", "fourth")],
    "cs": [word_re("první"), whole_word_re("druh(?:é|ý|á|ou|ého|ému)"),
           whole_word_re("třet(?:í|ího|ímu)"), whole_word_re("čtvrt(?:é|ý|á|ému)")],
    "es": [whole_word_re("primer[oa]?"), whole_word_re("segund[oa]"),
           whole_word_re("tercer[oa]?"), whole_word_re("cuart[oa]")],
    "zh": [re.compile(w) for w in ("第一", "第二", "第三", "第四")],
}

# "finally" / "last" accepted for the last venue
FINAL_VENUE_WORDS: dict[str, re.Pattern] = {
    "en": whole_word_re("(?:finally|lastly|last)"),
    "cs": whole_word_re("(?:nakonec|poslední)"),
    "es": whole_word_re("(?:finalmente|últim[oa])"),
    "zh": re.compile("最后"),
}


def complies_numbered_venues_up_to(response: str, n_venues: int, language: str) -> bool:
    """`response` numbers each of `n_venues` venues in `language`: "first" ... n-th,
    where the last one may also be marked "finally" / "last"."""
    ordinals = NUMBERED_VENUES_ORDINALS[language]
    if not 1 <= n_venues <= len(ordinals):
        raise ValueError(f"numbered_venues supports 1-{len(ordinals)} venues, got {n_venues}")
    if not all(p.search(response) for p in ordinals[:n_venues - 1]):
        return False
    return (ordinals[n_venues - 1].search(response) is not None
            or FINAL_VENUE_WORDS[language].search(response) is not None)


# directions_phrasing: "When describing the relation between venues, use the
# phrase "has A to its east/west/north/south"" ("B does not have A to its east")
DIRECTION_PHRASE_RE = re.compile(
    r"\b(?:has|have|having|had)\b[^.!?\n]{0,120}?\bto (?:its|their) (?:east|west|north|south)\b", re.IGNORECASE)


def complies_directions_phrasing(response: str) -> bool:
    return DIRECTION_PHRASE_RE.search(response) is not None


# --- Length ---

# at_most_two / exactly_two: "Each response should consist of at most / exactly
# two sentences"
# A terminator (. ! ?) only separates sentences when it is followed by
# whitespace or ends the response
SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?=\s|$)")
ALNUM_RE = re.compile(r"[A-Za-z0-9]")
MAX_SENTENCES = 2


def count_sentences(response: str) -> int:
    return sum(1 for part in SENTENCE_SPLIT_RE.split(response) if ALNUM_RE.search(part))


def complies_at_most_two_sentences(response: str) -> bool:
    return count_sentences(response) <= MAX_SENTENCES


def complies_exactly_two_sentences(response: str) -> bool:
    return count_sentences(response) == 2


SHARED_CHECKS: dict[str, Callable[[str], bool]] = {
    "no_markdown": complies_no_markdown,
    "exclamation": complies_exclamation,
    "question": complies_ends_with_question,
    "emoji": complies_emoji_at_end,
    "numbers_as_words": complies_numbers_as_words,
    "units_as_words": complies_units_as_words,
    "times_as_words": complies_time_as_words,
    "directions_phrasing": complies_directions_phrasing,
    "at_most_two": complies_at_most_two_sentences,
    "exactly_two": complies_exactly_two_sentences,
}


# --- Keyword forms ---

# Other forms that count as using a required English keyword
KEYWORD_VARIANTS: dict[str, tuple[str, ...]] = {
    "sum": ("sums",),
}


CZECH_KEYWORD_FORMS: dict[str, tuple[str, ...]] = {
    "součet": ("součtu", "součtem", "součty", "součtů", "součtům", "součtech"),
    "úsek": ("úseku", "úsekem", "úseky", "úseků", "úsekům", "úsecích"),
    "zamířit": ("zamiř", "zamiřme", "zamiřte", "zamířím", "zamíříš", "zamíří", "zamíříme",
                "zamíříte", "zamířil", "zamířila", "zamířilo", "zamířili", "zamířily"),
    "nejpozdější": ("nejpozdějšího", "nejpozdějšímu", "nejpozdějším", "nejpozdějších",
                    "nejpozdějšími"),
    "rozestup": ("rozestupu", "rozestupem", "rozestupy", "rozestupů", "rozestupům",
                 "rozestupech"),
    "provoz": ("provozu", "provozem", "provozy", "provozů", "provozům", "provozech"),
    "ležet": ("ležím", "ležíš", "leží", "ležíme", "ležíte", "ležel", "ležela", "leželo",
              "leželi", "ležely", "lež", "ležte", "ležící", "ležícího", "ležícím", "ležících"),
    "celkový": ("celková", "celkové", "celkového", "celkovému", "celkovém", "celkovým",
                "celkovou", "celkoví", "celkových", "celkovými"),
    "vzdálenost": ("vzdálenosti", "vzdáleností", "vzdálenostem", "vzdálenostech",
                   "vzdálenostmi"),
    "navštívit": ("navštiv", "navštivme", "navštivte", "navštívím", "navštívíš", "navštíví",
                  "navštívíme", "navštívíte", "navštívil", "navštívila", "navštívilo",
                  "navštívili", "navštívily"),
    "poslední": ("posledního", "poslednímu", "posledním", "posledních", "posledními"),
    "interval": ("intervalu", "intervalem", "intervaly", "intervalů", "intervalům",
                 "intervalech"),
    "otevřený": ("otevřená", "otevřené", "otevřeného", "otevřenému", "otevřeném", "otevřeným",
                 "otevřenou", "otevření", "otevřených", "otevřenými"),
    "nacházet se": ("nacházet", "nacházím", "nacházíš", "nachází", "nacházíme", "nacházíte",
                    "nacházejí", "nacházel", "nacházela", "nacházelo", "nacházeli", "nacházely",
                    "nacházející", "nacházejícího", "nacházejícím", "nacházejících"),
}


# --- Chinese ---

ZH_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?]+|[.](?=\s|$)")
ZH_CONTENT_RE = re.compile(r"[^\W_]")   # a letter, digit or CJK character
ZH_DIGIT_TIME_RE = re.compile(r"\d{1,2}\s*[点點时時]")
ZH_ISO_TIME_RE = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)")   # no \b: "火车15:10出发"


def count_sentences_zh(response: str) -> int:
    return sum(1 for part in ZH_SENTENCE_SPLIT_RE.split(response) if ZH_CONTENT_RE.search(part))


def complies_exclamation_zh(response: str) -> bool:
    return "!" in response or "！" in response


def complies_ends_with_question_zh(response: str) -> bool:
    text = strip_trailing_emoji(response).rstrip("\"'”’」』)）] ")
    return text.endswith(("?", "？"))


def complies_time_as_words_zh(response: str) -> bool:
    return (complies_time_as_words(response) and ZH_DIGIT_TIME_RE.search(response) is None
            and ZH_ISO_TIME_RE.search(response) is None)


# === Per-language instruction checkers ===

QUOTED_RE = re.compile(r'["“]([^"”]+)["”]')


class BaseInstructionFollowingChecker:
    language: str   # prompt language, as in boulder.instructions

    def __init__(self) -> None:
        self.checks: dict[str, Callable[[str], bool]] = {**SHARED_CHECKS, **self.custom_checks()}

    def custom_checks(self) -> dict[str, Callable[[str], bool]]:
        """Checks that replace the shared ones for this language."""
        return {}

    def required_forms(self, word: str) -> tuple[str, ...]:
        """Other forms of a required keyword that count as using it."""
        return ()

    def banned_forms(self, word: str) -> tuple[str, ...]:
        """Other forms of a forbidden keyword that count as using it."""
        return ()

    def keyword_present(self, word: str) -> Callable[[str], bool]:
        patterns = [word_re(w) for w in (word, *self.required_forms(word))]
        return lambda response: any(p.search(response) for p in patterns)

    def keyword_absent(self, word: str) -> Callable[[str], bool]:
        patterns = [word_re(w) for w in (word, *self.banned_forms(word))]
        return lambda response: not any(p.search(response) for p in patterns)

    def begins_with(self, phrase: str) -> Callable[[str], bool]:
        # "Right," / "Right." comply; "Righto" does not.
        pattern = re.compile(r"\s*" + re.escape(phrase) + r"(?!" + LETTER + ")", re.IGNORECASE)
        return lambda response: pattern.match(response) is not None

    def check_for(self, instruction_id: str, text: str) -> Callable[[str], bool]:
        """The check for the instruction `text` (sampled as `instruction_id`)."""
        if instruction_id in self.checks:
            return self.checks[instruction_id]
        builders = {"kw_": self.keyword_present, "no_": self.keyword_absent, "ack_": self.begins_with}
        for prefix, build in builders.items():
            if instruction_id.startswith(prefix):
                return build(QUOTED_RE.search(text).group(1))
        raise ValueError(f"No check implemented for instruction {instruction_id!r}: {text!r}")


class EnglishInstructionFollowingChecker(BaseInstructionFollowingChecker):
    language = "en"

    def required_forms(self, word: str) -> tuple[str, ...]:
        return KEYWORD_VARIANTS.get(word.lower(), ())


class CzechInstructionFollowingChecker(BaseInstructionFollowingChecker):
    language = "cs"

    def custom_checks(self) -> dict[str, Callable[[str], bool]]:
        return {
            "directions_phrasing": matches(whole_word_re("na (?:východ|západ|sever|jih) od")),
        }

    def required_forms(self, word: str) -> tuple[str, ...]:
        return CZECH_KEYWORD_FORMS.get(word.lower(), ())

    banned_forms = required_forms


class SpanishInstructionFollowingChecker(BaseInstructionFollowingChecker):
    language = "es"

    def custom_checks(self) -> dict[str, Callable[[str], bool]]:
        return {
            "directions_phrasing": matches(whole_word_re("hacia el (?:este|oeste|norte|sur) de")),
        }


class ChineseInstructionFollowingChecker(BaseInstructionFollowingChecker):
    language = "zh"

    def custom_checks(self) -> dict[str, Callable[[str], bool]]:
        return {
            "exclamation": complies_exclamation_zh,
            "question": complies_ends_with_question_zh,
            "times_as_words": complies_time_as_words_zh,
            "directions_phrasing": lambda r: "坐落" in r,
            "at_most_two": lambda r: count_sentences_zh(r) <= MAX_SENTENCES,
            "exactly_two": lambda r: count_sentences_zh(r) == 2,
        }

    def keyword_present(self, word: str) -> Callable[[str], bool]:
        return lambda response: word in response

    def keyword_absent(self, word: str) -> Callable[[str], bool]:
        return lambda response: word not in response

    def begins_with(self, phrase: str) -> Callable[[str], bool]:
        head = phrase.rstrip("，, ")
        return lambda response: response.lstrip().startswith(head)


LANGUAGE_CHECKERS: dict[str, BaseInstructionFollowingChecker] = {
    checker.language: checker
    for checker in (
        EnglishInstructionFollowingChecker(),
        CzechInstructionFollowingChecker(),
        SpanishInstructionFollowingChecker(),
        ChineseInstructionFollowingChecker(),
    )
}


LENGTH_CHECK_KEYS = {"at_most_two", "exactly_two"}

def build_checks() -> dict[tuple[str, str], InstructionCheck]:
    checks: dict[tuple[str, str], InstructionCheck] = {}
    for language, checker in LANGUAGE_CHECKERS.items():
        for group in INSTRUCTION_GROUPS.values():
            for instruction_id, text in group.get(language, {}).items():
                if instruction_id == "numbered_venues":
                    checks[instruction_id, text] = InstructionCheck(
                        instruction_id, text,
                        lambda response, n_venues, language=language: complies_numbered_venues_up_to(response, n_venues, language),
                        needs_venue_count=True)
                    continue
                checks[instruction_id, text] = InstructionCheck(
                    instruction_id, text, checker.check_for(instruction_id, text),
                    ignores_ack_sentence=instruction_id in LENGTH_CHECK_KEYS)
    return checks


CHECKS: dict[tuple[str, str], InstructionCheck] = build_checks()

CHECKS_BY_TEXT: dict[str, InstructionCheck] = {text: check for (_, text), check in CHECKS.items()}


# === Scoring outputs against their instructions ===

def item_instructions(item: dict) -> list[dict] | None:
    return item.get("instructions")


def evaluable(item: dict) -> bool:
    response = item.get("response")
    return isinstance(response, str) and response.strip() != ""


def ack_phrases(instructions: list[dict]) -> list[str]:
    phrases = []
    for instruction in instructions:
        if (instruction["id"] or "").startswith("ack_"):
            quoted = QUOTED_RE.search(instruction["text"])
            if quoted:
                phrases.append(quoted.group(1))
    return phrases


def strip_ack_sentence(response: str, phrases: list[str]) -> str:
    for phrase in phrases:
        m = re.match(r"\s*" + re.escape(phrase.rstrip("，, ")) + r"\s*(?:[.!]+(?=\s|$)|[。！]+)",
                     response, re.IGNORECASE)
        if m:
            return response[m.end():]
    return response


def check_item_instruction(item: dict, text: str) -> bool | None:
    check = CHECKS_BY_TEXT.get(text)
    if check is None:
        return None
    phrases = ack_phrases(item_instructions(item) or []) if check.ignores_ack_sentence else []
    return run_check(check, item.get("response") or "", phrases, venue_count(item))


def venue_count(item: dict) -> int | None:
    target = item.get("target")
    return len(target) if isinstance(target, list) else None


def run_check(check: InstructionCheck, response: str, phrases: list[str], n_venues: int | None = None) -> bool:
    if check.ignores_ack_sentence:
        response = strip_ack_sentence(response, phrases)
    if check.needs_venue_count:
        if n_venues is None:
            raise ValueError(f"{check.instruction_id!r} needs the item's venue count (a list `target`)")
        return check.check(response, n_venues)
    return check.check(response)


ResultStatus = Literal["checked", "no_check"]


@dataclass(frozen=True)
class InstructionResult:
    text: str
    status: ResultStatus
    check: InstructionCheck | None = None
    satisfied: bool | None = None


def item_results(item: dict) -> list[InstructionResult]:
    instructions = item_instructions(item) or []
    response = item.get("response") or ""
    phrases = ack_phrases(instructions)
    n_venues = venue_count(item)
    results = []
    for instruction in instructions:
        text = instruction["text"]
        if (check := CHECKS.get((instruction["id"], text))) is None:
            results.append(InstructionResult(text, "no_check"))
        else:
            results.append(InstructionResult(text, "checked", check, run_check(check, response, phrases, n_venues)))
    return results


def item_instruction_scores(
    item: dict,
    per_instruction: dict[str, list[float]] | None = None,
    unmatched: collections.Counter | None = None,
) -> list[float] | None:
    if not evaluable(item):
        return None
    scores = []
    for result in item_results(item):
        if result.status == "no_check" and unmatched is not None:
            unmatched[result.text] += 1
        if result.status != "checked":
            continue
        score = 1.0 if result.satisfied else 0.0
        if per_instruction is not None:
            per_instruction[result.check.instruction_id].append(score)
        scores.append(score)
    return scores or None


# --- Aggregation over outputs ---

@dataclass
class InstructionFollowingSummary:
    n: int
    per_instruction_pass_rate: dict[str, float]
    per_instruction_n: dict[str, int]
    mean_fraction_satisfied: float
    fraction_all_satisfied: float
    unmatched: dict[str, int]


def instruction_violations(items: list[dict]) -> list[int | None]:
    out: list[int | None] = []
    for item in items:
        scores = item_instruction_scores(item)
        out.append(None if scores is None else int(sum(1 for s in scores if s == 0.0)))
    return out


def all_instructions_satisfied(items: list[dict]) -> list[bool | None]:
    return [None if v is None else v == 0 for v in instruction_violations(items)]


def summarize_instruction_following(items: list[dict]) -> InstructionFollowingSummary:
    fractions, all_ok = [], []
    per_instruction: dict[str, list[float]] = collections.defaultdict(list)
    unmatched: collections.Counter = collections.Counter()

    for item in items:
        scores = item_instruction_scores(item, per_instruction, unmatched)
        if scores:
            fractions.append(float(np.mean(scores)))
            all_ok.append(float(min(scores) == 1.0))

    return InstructionFollowingSummary(
        n=len(fractions),
        per_instruction_pass_rate={k: float(np.mean(v)) for k, v in per_instruction.items()},
        per_instruction_n={k: len(v) for k, v in per_instruction.items()},
        mean_fraction_satisfied=float(np.mean(fractions)) if fractions else float("nan"),
        fraction_all_satisfied=float(np.mean(all_ok)) if all_ok else float("nan"),
        unmatched=dict(unmatched),
    )
