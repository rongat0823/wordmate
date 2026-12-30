"""Quiz questions built from saved words, preferring the common meaning chosen by the AI."""
import math
import random
import re

from app.dictionary import decode_saved, first_definition

BLANK = '____'
OPTION_COUNT = 4
RECENT_ANSWERS = 5


def is_form_of(token: str, part: str) -> bool:
    """True for the word itself and relatives sharing most of its start (significant, significance)."""
    token, part = token.casefold(), part.casefold()
    if len(part) < 3:
        return token == part
    needed = max(3, math.ceil(len(part) * 0.7))
    return token[:needed] == part[:needed]


def hide_word(text: str, word: str) -> str:
    parts = re.findall(r'[^\W\d_]+', word)
    return re.sub(r'[A-Za-zÀ-ÿ]+',
                  lambda match: BLANK if any(is_form_of(match[0], part) for part in parts) else match[0], text)


def extract_legacy_first_meaning(explanation: str) -> str | None:
    match = re.search(r'^\s*\d+\.\s*\[[^\]]+\]\s*[-–—]\s*(.+)$', explanation, re.MULTILINE)
    return match.group(1).strip() if match else None


def clearest_definition(dictionary: dict | None, word: str) -> str | None:
    """The first definition that does not use the word itself, so nothing has to be hidden."""
    for meaning in (dictionary or {}).get('meanings', []):
        for item in meaning.get('definitions', []):
            text = str(item.get('definition', '')).strip()
            if text and hide_word(text, word) == text:
                return text
    return first_definition(dictionary)


def build_candidate(item: dict, chinese: dict | None) -> dict | None:
    word = item['word']
    if chinese and chinese.get('meanings'):
        common = chinese['meanings'][0]
        return {'id': item['id'], 'word': word, 'all_zh': {meaning['zh'] for meaning in chinese['meanings']},
                'zh': common['zh'],
                'question': f"哪個單字的意思是「{hide_word(common['zh'], word)}」？（{common['partOfSpeech']}）",
                'hint': hide_word(common['definition'], word)}
    definition = (clearest_definition(decode_saved(item['explanation']), word)
                  or extract_legacy_first_meaning(item['explanation']))
    if not definition:
        return None
    return {'id': item['id'], 'word': word, 'all_zh': set(), 'zh': None,
            'question': f'Which word means: {hide_word(definition, word)}', 'hint': ''}


def find_example(item: dict, chinese: dict | None) -> dict:
    """An example for a word: the AI's (common meaning first), else the dictionary's, else empty."""
    meanings = (chinese or {}).get('meanings', [])
    for meaning in meanings:
        if meaning['example_en']:
            return {'word': item['word'], 'zh': meaning['zh'],
                    'example_en': meaning['example_en'], 'example_zh': meaning['example_zh']}
    result = {'word': item['word'], 'zh': meanings[0]['zh'] if meanings else '', 'example_en': '', 'example_zh': ''}
    for group in (decode_saved(item['explanation']) or {}).get('meanings', []):
        for definition in group.get('definitions', []):
            if definition.get('example'):
                # This sentence may show another meaning, so do not pair it with the Chinese.
                return {**result, 'zh': '', 'example_en': definition['example']}
    return result


def weakness(answers: list[bool]) -> float:
    """From 0 (well known) to 1 (often wrong). A word never asked is 0.5, between the two."""
    return (answers.count(False) + 1) / (len(answers) + 2)


def make_question(candidates: list[dict], asked: set[int],
                  recent: dict[int, list[bool]] | None = None) -> dict | None:
    """The weakest word not asked yet (random among equals), or None when the round is over."""
    waiting = [item for item in candidates if item['id'] not in asked]
    if not waiting:
        return None
    scores = {item['id']: weakness((recent or {}).get(item['id'], [])) for item in waiting}
    correct = random.choice([item for item in waiting if scores[item['id']] == max(scores.values())])
    others = [item for item in candidates if item is not correct]
    # A word with the same Chinese meaning would be a second right answer.
    distinct = [item for item in others if correct['zh'] is None or correct['zh'] not in item['all_zh']]
    wrong = random.sample(distinct, min(len(distinct), OPTION_COUNT - 1))
    options = [item['word'] for item in [correct, *wrong]]
    random.shuffle(options)
    return {'question_id': correct['id'], 'question': correct['question'], 'hint': correct['hint'],
            'options': options, 'remaining': len(waiting) - 1}
