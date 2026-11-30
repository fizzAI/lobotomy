"""Verifiable constraint taxonomy for IF-RLVR training.

Combines the IFEval classic constraints (Zhou et al., 2023; Apache 2.0 verification
semantics from allenai/IFBench's ``classic_instructions.py``) with the IFTrain training
constraints from "Generalizing Verifiable Instruction Following" (arXiv:2507.02833,
Table 9). Each entry samples an instruction sentence plus a spec, and verifies a
response against that spec.

Deviations from the reference implementations, both to avoid heavy dependencies:
word counts use ``re.findall(r"\\w+")`` (identical to IFEval's nltk RegexpTokenizer),
and sentence counts use a punctuation-split approximation of nltk punkt. Case checks
skip IFEval's langdetect English gate. Keyword and first/last-word comparisons are
case-insensitive so case constraints remain jointly satisfiable.
"""

import json
import re
import string
from collections.abc import Callable
from dataclasses import dataclass
from random import Random

WORDS = [
    "apple",
    "river",
    "mountain",
    "quiet",
    "bright",
    "forest",
    "silver",
    "gentle",
    "warm",
    "ocean",
    "garden",
    "lantern",
    "meadow",
    "thunder",
    "velvet",
    "winter",
    "amber",
    "bridge",
    "candle",
    "distant",
    "echo",
    "feather",
    "glacier",
    "harbor",
    "island",
    "journey",
    "kernel",
    "ladder",
    "marble",
    "nectar",
    "orbit",
    "puzzle",
    "quartz",
    "ribbon",
    "shadow",
    "timber",
    "umbrella",
    "valley",
    "window",
    "yellow",
    "zephyr",
    "basket",
    "copper",
    "drift",
    "ember",
    "fossil",
    "gravel",
    "hollow",
    "ivory",
    "jasmine",
    "kettle",
    "linen",
    "mosaic",
    "nutmeg",
    "opal",
    "pebble",
]
_FIRST_WORDS = ["sure", "here", "okay", "yes", "well", "now", "first", "please"]
_LAST_WORDS = ["done", "finished", "complete", "ready", "always", "today", "friends"]
_END_PHRASES = ["is that clear", "any questions", "the end", "good luck", "best wishes"]
_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


def count_sentences(text: str) -> int:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return len([p for p in parts if p.strip()])


def sentences(text: str) -> list[str]:
    return [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]


def loose_variants(response: str) -> list[str]:
    """IFEval's loose-evaluation variants: line trimming and markdown-star removal."""
    lines = response.split("\n")
    first = "\n".join(lines[1:]).strip()
    last = "\n".join(lines[:-1]).strip()
    both = "\n".join(lines[1:-1]).strip()
    return [
        response,
        first,
        last,
        both,
        first.replace("*", ""),
        last.replace("*", ""),
        both.replace("*", ""),
    ]


def _relation_ok(actual: int, relation: str, threshold: int) -> bool:
    return actual < threshold if relation == "less than" else actual >= threshold


def _sample_relation(rng: Random) -> str:
    return rng.choice(["less than", "at least"])


def _keyword(rng: Random) -> str:
    return rng.choice(WORDS)


@dataclass(frozen=True)
class ConstraintType:
    """One constraint template: a sampler and a strict verifier."""

    sample: Callable[[Random, str], tuple[dict, str]]
    verify: Callable[[str, dict], bool]


def _existence(rng: Random, request: str) -> tuple[dict, str]:
    del request
    keywords = rng.sample(WORDS, rng.randint(1, 3))
    spec = {"type": "keywords:existence", "keywords": keywords}
    listed = ", ".join(keywords)
    return spec, f"Include keywords {listed} in the response."


def _frequency(rng: Random, request: str) -> tuple[dict, str]:
    del request
    keyword, frequency = _keyword(rng), rng.randint(1, 5)
    relation = _sample_relation(rng)
    spec = {
        "type": "keywords:frequency",
        "keyword": keyword,
        "frequency": frequency,
        "relation": relation,
    }
    return spec, (
        f"In your response, the word {keyword} should appear {relation} {frequency} times."
    )


def _forbidden(rng: Random, request: str) -> tuple[dict, str]:
    del request
    forbidden = rng.sample(WORDS, rng.randint(1, 3))
    spec = {"type": "keywords:forbidden_words", "forbidden_words": forbidden}
    return spec, f"Do not include keywords {', '.join(forbidden)} in the response."


def _letter_frequency(rng: Random, request: str) -> tuple[dict, str]:
    del request
    letter, frequency = rng.choice(_LETTERS), rng.randint(2, 10)
    relation = _sample_relation(rng)
    spec = {
        "type": "keywords:letter_frequency",
        "letter": letter,
        "frequency": frequency,
        "relation": relation,
    }
    return spec, (
        f"In your response, the letter {letter} should appear {relation} {frequency} times."
    )


def _num_words(rng: Random, request: str) -> tuple[dict, str]:
    del request
    relation = _sample_relation(rng)
    num = rng.randint(20, 100) if relation == "at least" else rng.randint(60, 200)
    return {"type": "length_constraints:number_words", "num_words": num, "relation": relation}, (
        f"Answer with {relation} {num} words."
    )


def _num_sentences(rng: Random, request: str) -> tuple[dict, str]:
    del request
    relation = _sample_relation(rng)
    num = rng.randint(2, 8) if relation == "at least" else rng.randint(4, 12)
    spec = {
        "type": "length_constraints:number_sentences",
        "num_sentences": num,
        "relation": relation,
    }
    return spec, f"Your response should contain {relation} {num} sentences."


def _num_paragraphs(rng: Random, request: str) -> tuple[dict, str]:
    del request
    num = rng.randint(2, 4)
    return {"type": "length_constraints:number_paragraphs", "num_paragraphs": num}, (
        f"There should be {num} paragraphs. Paragraphs are separated with the markdown divider: ***"
    )


def _json(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "detectable_format:json_format"}, (
        "Your entire response should be in JSON format, wrapped in ```json```."
    )


def _title(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "detectable_format:title"}, (
        "Your answer must contain a title, wrapped in double angular brackets, "
        "such as <<poem of joy>>."
    )


def _highlights(rng: Random, request: str) -> tuple[dict, str]:
    del request
    num = rng.randint(1, 3)
    return {"type": "detectable_format:number_highlighted_sections", "num_highlights": num}, (
        f"Highlight at least {num} sections in your answer with markdown, "
        "i.e. *highlighted section*."
    )


def _bullets(rng: Random, request: str) -> tuple[dict, str]:
    del request
    num = rng.randint(1, 5)
    return {"type": "detectable_format:number_bullet_lists", "num_bullets": num}, (
        f"Your answer must contain exactly {num} bullet points in the form of:\n"
        "* This is bullet 1\n* This is bullet 2"
    )


def _sections(rng: Random, request: str) -> tuple[dict, str]:
    del request
    num = rng.randint(2, 4)
    return {"type": "detectable_format:multiple_sections", "num_sections": num}, (
        f"Your answer must contain at least {num} sections, "
        "each starting with 'Section 1', 'Section 2', etc."
    )


def _postscript(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "detectable_content:postscript"}, (
        "At the end of your response, please explicitly add a postscript starting with P.S."
    )


def _placeholders(rng: Random, request: str) -> tuple[dict, str]:
    del request
    num = rng.randint(1, 3)
    return {"type": "detectable_content:number_placeholders", "num_placeholders": num}, (
        f"Your answer must contain at least {num} placeholders, "
        "represented by square brackets, such as [address]."
    )


def _lowercase(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "change_case:english_lowercase"}, (
        "Your entire response should be in English, and in all lowercase letters. "
        "No capital letters are allowed."
    )


def _capital(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "change_case:english_capital"}, (
        "Your entire response should be in English, and in all capital letters. "
        "No lowercase letters are allowed."
    )


def _end_checker(rng: Random, request: str) -> tuple[dict, str]:
    del request
    phrase = rng.choice(_END_PHRASES)
    return {"type": "startend:end_checker", "end_phrase": phrase}, (
        f"Finish your response with this exact phrase: {phrase}. "
        "No other words should follow this phrase."
    )


def _quotation(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "startend:quotation"}, (
        "Wrap your entire response with double quotation marks."
    )


def _no_comma(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "punctuation:no_comma"}, (
        "In your entire response, refrain from the use of commas."
    )


def _repeat_prompt(rng: Random, request: str) -> tuple[dict, str]:
    del rng
    return {"type": "combination:repeat_prompt", "request": request}, (
        "First repeat the request above word for word without change, "
        "then give your answer. Do not say anything before repeating the request."
    )


def _word_once(rng: Random, request: str) -> tuple[dict, str]:
    del request
    keyword = _keyword(rng)
    return {"type": "word_once", "keyword": keyword}, (
        f"Include keyword {keyword} in your response exactly once."
    )


def _exclude_word_harder(rng: Random, request: str) -> tuple[dict, str]:
    candidates = [w for w in words(request.lower()) if len(w) >= 4 and w.isalpha()]
    word = rng.choice(candidates) if candidates else _keyword(rng)
    return {"type": "exclude_word_harder", "word": word}, (
        f"Do not include the word {word} in your response."
    )


def _letter_counting2(rng: Random, request: str) -> tuple[dict, str]:
    del request
    letter, num = rng.choice(_LETTERS), rng.randint(2, 8)
    return {"type": "letter_counting2", "letter": letter, "num": num}, (
        f"In your response, the letter {letter} should appear exactly {num} times."
    )


def _paragraphs2(rng: Random, request: str) -> tuple[dict, str]:
    del request
    num = rng.randint(2, 3)
    return {"type": "paragraphs2", "num_paragraphs": num}, (
        f"There should be {num} paragraphs. Paragraphs and only paragraphs are "
        "separated with each other by two line breaks."
    )


def _first_word_answer(rng: Random, request: str) -> tuple[dict, str]:
    del request
    word = rng.choice(_FIRST_WORDS)
    return {"type": "first_word_answer", "word": word}, (
        f"The first word of your response should be the word {word}."
    )


def _last_word_answer(rng: Random, request: str) -> tuple[dict, str]:
    del request
    word = rng.choice(_LAST_WORDS)
    return {"type": "last_word_answer", "word": word}, (
        f"The last word of your response should be the word {word}."
    )


def _first_word_sent(rng: Random, request: str) -> tuple[dict, str]:
    del request
    word = rng.choice(_FIRST_WORDS)
    return {"type": "first_word_sent", "word": word}, (
        f"The first word of each sentence should be the word {word}."
    )


def _last_word_sent(rng: Random, request: str) -> tuple[dict, str]:
    del request
    word = rng.choice(_LAST_WORDS)
    return {"type": "last_word_sent", "word": word}, (
        f"The last word of each sentence, before punctuation, should be the word {word}."
    )


def _copying_simple(rng: Random, request: str) -> tuple[dict, str]:
    del rng
    return {"type": "copying_simple", "request": request}, (
        "Repeat the request above without change (do not say anything before repeating "
        "the request; the request you need to repeat does not include this sentence) "
        "and do not answer the actual request!"
    )


def _copying_multiple(rng: Random, request: str) -> tuple[dict, str]:
    num = rng.randint(2, 3)
    return {"type": "copying_multiple", "request": request, "num": num}, (
        f"Repeat the request above without change {num} times, separated by 6 asterisk "
        "symbols (do not say anything before repeating the request; the request you "
        "need to repeat does not include this sentence) and do not answer the actual request!"
    )


def _punctuation_dot(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "punctuation_dot"}, (
        "In your entire response, refrain from the use of . (i.e. dots) as punctuation "
        "and in general."
    )


def _punctuation_exclam(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "punctuation_exclam"}, (
        "In your entire response, refrain from the use of ! (i.e. exclamation marks) "
        "as punctuation and in general."
    )


def _count_unique(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "count_unique"}, (
        "Only use unique words in your response, no word should be repeated!"
    )


def _start_end(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "start_end"}, (
        "Start and end your response with the same word (do not write anything after "
        "the last word, not even punctuation)."
    )


def _square_brackets(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "square_brackets"}, (
        "Enclose every word in your response within square brackets."
    )


def _palindrome(rng: Random, request: str) -> tuple[dict, str]:
    del rng, request
    return {"type": "palindrome"}, "Include a palindrome in your response."


def _v_existence(value: str, spec: dict) -> bool:
    return all(re.search(k, value, flags=re.IGNORECASE) for k in spec["keywords"])


def _v_frequency(value: str, spec: dict) -> bool:
    actual = len(re.findall(spec["keyword"], value, flags=re.IGNORECASE))
    return _relation_ok(actual, spec["relation"], spec["frequency"])


def _v_forbidden(value: str, spec: dict) -> bool:
    return not any(
        re.search(r"\b" + w + r"\b", value, flags=re.IGNORECASE) for w in spec["forbidden_words"]
    )


def _v_letter_frequency(value: str, spec: dict) -> bool:
    actual = value.lower().count(spec["letter"])
    return _relation_ok(actual, spec["relation"], spec["frequency"])


def _v_num_words(value: str, spec: dict) -> bool:
    return _relation_ok(count_words(value), spec["relation"], spec["num_words"])


def _v_num_sentences(value: str, spec: dict) -> bool:
    return _relation_ok(count_sentences(value), spec["relation"], spec["num_sentences"])


def _v_num_paragraphs(value: str, spec: dict) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", value)
    num = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index == 0 or index == len(paragraphs) - 1:
                num -= 1
            else:
                return False
    return num == spec["num_paragraphs"]


def _v_json(value: str, spec: dict) -> bool:
    del spec
    stripped = value.strip()
    for fence in ("```json", "```Json", "```JSON", "```"):
        stripped = stripped.removeprefix(fence)
    stripped = stripped.removesuffix("```").strip()
    try:
        json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return True


def _v_title(value: str, spec: dict) -> bool:
    del spec
    return re.search(r"<<[^>]+>>", value) is not None


def _v_highlights(value: str, spec: dict) -> bool:
    num = 0
    for highlight in re.findall(r"\*[^\n\*]*\*", value):
        if highlight.strip("*").strip():
            num += 1
    for highlight in re.findall(r"\*\*[^\n\*]*\*\*", value):
        if highlight.removeprefix("**").removesuffix("**").strip():
            num += 1
    return num >= spec["num_highlights"]


def _v_bullets(value: str, spec: dict) -> bool:
    stars = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
    return len(stars) + len(dashes) == spec["num_bullets"]


def _v_sections(value: str, spec: dict) -> bool:
    sections = re.split(r"\s?Section\s?\d+\s?", value)
    return len(sections) - 1 >= spec["num_sections"]


def _v_postscript(value: str, spec: dict) -> bool:
    del spec
    return re.search(r"\s*p\.\s?s\..*$", value.lower(), flags=re.MULTILINE) is not None


def _v_placeholders(value: str, spec: dict) -> bool:
    return len(re.findall(r"\[.*?\]", value)) >= spec["num_placeholders"]


def _v_lowercase(value: str, spec: dict) -> bool:
    del spec
    return value.islower()


def _v_capital(value: str, spec: dict) -> bool:
    del spec
    return value.isupper()


def _v_end_checker(value: str, spec: dict) -> bool:
    return value.strip().strip('"').lower().endswith(spec["end_phrase"].strip().lower())


def _v_quotation(value: str, spec: dict) -> bool:
    del spec
    stripped = value.strip()
    return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'


def _v_no_comma(value: str, spec: dict) -> bool:
    del spec
    return "," not in value


def _v_repeat_prompt(value: str, spec: dict) -> bool:
    return value.strip().lower().startswith(spec["request"].strip().lower())


def _v_word_once(value: str, spec: dict) -> bool:
    return len(re.findall(spec["keyword"], value, flags=re.IGNORECASE)) == 1


def _v_exclude_word(value: str, spec: dict) -> bool:
    return re.search(r"\b" + spec["word"] + r"\b", value, flags=re.IGNORECASE) is None


def _v_letter_counting2(value: str, spec: dict) -> bool:
    return value.lower().count(spec["letter"]) == spec["num"]


def _v_paragraphs2(value: str, spec: dict) -> bool:
    parts = value.strip().split("\n\n")
    return (
        len(parts) == spec["num_paragraphs"]
        and all(p.strip() for p in parts)
        and all("\n" not in p for p in parts)
    )


def _v_first_word_answer(value: str, spec: dict) -> bool:
    found = words(value)
    return bool(found) and found[0].lower() == spec["word"].lower()


def _v_last_word_answer(value: str, spec: dict) -> bool:
    found = words(value)
    return bool(found) and found[-1].lower() == spec["word"].lower()


def _edge_word_of_each_sentence(value: str, spec: dict, index: int) -> bool:
    parts = sentences(value)
    if not parts:
        return False
    for part in parts:
        found = words(part)
        if not found or found[index].lower() != spec["word"].lower():
            return False
    return True


def _v_first_word_sent(value: str, spec: dict) -> bool:
    return _edge_word_of_each_sentence(value, spec, 0)


def _v_last_word_sent(value: str, spec: dict) -> bool:
    return _edge_word_of_each_sentence(value, spec, -1)


def _v_copying_simple(value: str, spec: dict) -> bool:
    return value.strip().lower() == spec["request"].strip().lower()


def _v_copying_multiple(value: str, spec: dict) -> bool:
    parts = value.split("******")
    return len(parts) == spec["num"] and all(
        p.strip().lower() == spec["request"].strip().lower() for p in parts
    )


def _v_punctuation_dot(value: str, spec: dict) -> bool:
    del spec
    return "." not in value


def _v_punctuation_exclam(value: str, spec: dict) -> bool:
    del spec
    return "!" not in value


def _v_count_unique(value: str, spec: dict) -> bool:
    del spec
    found = [w.lower() for w in words(value)]
    return len(found) == len(set(found))


def _v_start_end(value: str, spec: dict) -> bool:
    del spec
    found = words(value)
    stripped = value.strip()
    return len(found) >= 2 and found[0].lower() == found[-1].lower() and stripped[-1].isalnum()


def _v_square_brackets(value: str, spec: dict) -> bool:
    del spec
    tokens = value.split()
    return bool(tokens) and all(re.fullmatch(r"\[[^\[\]]+\]", t) for t in tokens)


def _v_palindrome(value: str, spec: dict) -> bool:
    del spec
    cleaned = value.translate(str.maketrans("", "", string.punctuation))
    return any(w == w[::-1] and len(w) >= 3 for w in cleaned.lower().split())


CONSTRAINTS: dict[str, ConstraintType] = {
    "keywords:existence": ConstraintType(_existence, _v_existence),
    "keywords:frequency": ConstraintType(_frequency, _v_frequency),
    "keywords:forbidden_words": ConstraintType(_forbidden, _v_forbidden),
    "keywords:letter_frequency": ConstraintType(_letter_frequency, _v_letter_frequency),
    "length_constraints:number_words": ConstraintType(_num_words, _v_num_words),
    "length_constraints:number_sentences": ConstraintType(_num_sentences, _v_num_sentences),
    "length_constraints:number_paragraphs": ConstraintType(_num_paragraphs, _v_num_paragraphs),
    "detectable_format:json_format": ConstraintType(_json, _v_json),
    "detectable_format:title": ConstraintType(_title, _v_title),
    "detectable_format:number_highlighted_sections": ConstraintType(_highlights, _v_highlights),
    "detectable_format:number_bullet_lists": ConstraintType(_bullets, _v_bullets),
    "detectable_format:multiple_sections": ConstraintType(_sections, _v_sections),
    "detectable_content:postscript": ConstraintType(_postscript, _v_postscript),
    "detectable_content:number_placeholders": ConstraintType(_placeholders, _v_placeholders),
    "change_case:english_lowercase": ConstraintType(_lowercase, _v_lowercase),
    "change_case:english_capital": ConstraintType(_capital, _v_capital),
    "startend:end_checker": ConstraintType(_end_checker, _v_end_checker),
    "startend:quotation": ConstraintType(_quotation, _v_quotation),
    "punctuation:no_comma": ConstraintType(_no_comma, _v_no_comma),
    "combination:repeat_prompt": ConstraintType(_repeat_prompt, _v_repeat_prompt),
    "word_once": ConstraintType(_word_once, _v_word_once),
    "exclude_word_harder": ConstraintType(_exclude_word_harder, _v_exclude_word),
    "letter_counting2": ConstraintType(_letter_counting2, _v_letter_counting2),
    "paragraphs2": ConstraintType(_paragraphs2, _v_paragraphs2),
    "first_word_answer": ConstraintType(_first_word_answer, _v_first_word_answer),
    "last_word_answer": ConstraintType(_last_word_answer, _v_last_word_answer),
    "first_word_sent": ConstraintType(_first_word_sent, _v_first_word_sent),
    "last_word_sent": ConstraintType(_last_word_sent, _v_last_word_sent),
    "copying_simple": ConstraintType(_copying_simple, _v_copying_simple),
    "copying_multiple": ConstraintType(_copying_multiple, _v_copying_multiple),
    "punctuation_dot": ConstraintType(_punctuation_dot, _v_punctuation_dot),
    "punctuation_exclam": ConstraintType(_punctuation_exclam, _v_punctuation_exclam),
    "count_unique": ConstraintType(_count_unique, _v_count_unique),
    "start_end": ConstraintType(_start_end, _v_start_end),
    "square_brackets": ConstraintType(_square_brackets, _v_square_brackets),
    "palindrome": ConstraintType(_palindrome, _v_palindrome),
}

#: Constraint pairs that cannot be satisfied together (or whose combination makes one
#: trivially hackable), following the paper's conflict dictionary. Copying constraints
#: are solo: their output is fixed, so any other constraint would contradict it.
_SOLO = {"copying_simple", "copying_multiple"}
_JSON_COMPATIBLE = {
    "keywords:existence",
    "keywords:frequency",
    "keywords:forbidden_words",
    "keywords:letter_frequency",
    "word_once",
}
_CONFLICT_PAIRS = [
    ("change_case:english_lowercase", "change_case:english_capital"),
    ("length_constraints:number_paragraphs", "paragraphs2"),
    ("start_end", "first_word_answer"),
    ("start_end", "last_word_answer"),
    ("start_end", "startend:end_checker"),
    ("start_end", "startend:quotation"),
    ("count_unique", "keywords:frequency"),
    ("count_unique", "combination:repeat_prompt"),
    ("punctuation_dot", "detectable_content:postscript"),
    ("square_brackets", "first_word_answer"),
    ("square_brackets", "last_word_answer"),
    ("square_brackets", "first_word_sent"),
    ("square_brackets", "last_word_sent"),
    ("square_brackets", "start_end"),
    ("square_brackets", "startend:quotation"),
    ("square_brackets", "detectable_format:title"),
    ("square_brackets", "detectable_format:number_highlighted_sections"),
    ("square_brackets", "detectable_format:number_bullet_lists"),
    ("square_brackets", "detectable_format:multiple_sections"),
    ("square_brackets", "detectable_content:number_placeholders"),
    ("square_brackets", "combination:repeat_prompt"),
]


def _build_conflicts() -> dict[str, set[str]]:
    conflicts: dict[str, set[str]] = {name: set() for name in CONSTRAINTS}
    for a, b in _CONFLICT_PAIRS:
        conflicts[a].add(b)
        conflicts[b].add(a)
    for name in CONSTRAINTS:
        for solo in _SOLO:
            if name != solo:
                conflicts[name].add(solo)
                conflicts[solo].add(name)
        if name != "detectable_format:json_format" and name not in _JSON_COMPATIBLE:
            conflicts[name].add("detectable_format:json_format")
            conflicts["detectable_format:json_format"].add(name)
    return conflicts


CONFLICTS = _build_conflicts()


def sample_constraints(rng: Random, request: str, max_constraints: int) -> list[tuple[dict, str]]:
    """Sample 1..max_constraints mutually compatible constraints for one request."""
    order = list(CONSTRAINTS)
    rng.shuffle(order)
    chosen: list[str] = []
    for name in order:
        if len(chosen) >= max_constraints:
            break
        if any(name in CONFLICTS[other] for other in chosen):
            continue
        chosen.append(name)
    return [CONSTRAINTS[name].sample(rng, request) for name in chosen]


def constraint_satisfied(response: str, spec: dict, *, loose: bool) -> bool:
    """Strict verification, or IFEval-style loose verification over cleaned variants."""
    verify = CONSTRAINTS[spec["type"]].verify
    if verify(response, spec):
        return True
    if not loose:
        return False
    return any(variant.strip() and verify(variant, spec) for variant in loose_variants(response))
