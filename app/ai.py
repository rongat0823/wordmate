"""Traditional Chinese help written by a local Ollama model, based on dictionary definitions."""
import json
import os
import re
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get('OLLAMA_URL', 'http://ollama:11434')
MODEL = os.environ.get('WORDMATE_MODEL', 'qwen3:8b')
# Stored with every cached result: raise the number when the prompt changes.
VERSION = f'{MODEL}/1'

# Loading the model is the slow part, so keep it on the GPU between lookups.
KEEP_ALIVE = os.environ.get('OLLAMA_KEEP_ALIVE_TIME', '30m')
# Ollama reloads the model when this changes, so every request must use the same value.
CONTEXT_LENGTH = 4096

MAX_DEFINITIONS = 40
MAX_MEANINGS = 3
MIN_SHARE = 15
CJK = re.compile(r'[\u4e00-\u9fff]')


def is_traditional(text: str) -> bool:
    """Chinese that Big5 (Taiwan's legacy encoding) cannot store is almost always Simplified."""
    characters = CJK.findall(text)
    try:
        ''.join(characters).encode('cp950')
    except UnicodeEncodeError:
        return False
    return bool(characters)


class AIUnavailable(Exception):
    pass


def select_definitions(dictionary: dict) -> list[dict]:
    """Take the leading definitions of every part of speech, so long entries fit the prompt."""
    ranked = [(rank, group_index, {'partOfSpeech': group['partOfSpeech'], 'definition': item['definition']})
              for group_index, group in enumerate(dictionary['meanings'])
              for rank, item in enumerate(group['definitions'])]
    chosen = sorted(ranked, key=lambda x: x[:2])[:MAX_DEFINITIONS]
    return [item for _, _, item in sorted(chosen, key=lambda x: (x[1], x[0]))]


def list_definitions(definitions: list[dict]) -> str:
    return '\n'.join(f"{number}. [{item['partOfSpeech']}] {item['definition'][:200]}"
                     for number, item in enumerate(definitions, 1))


def call_ollama(path: str, payload: dict) -> dict:
    options = {'num_ctx': CONTEXT_LENGTH, **payload.pop('options', {})}
    payload = {'model': MODEL, 'stream': False, 'keep_alive': KEEP_ALIVE, 'options': options, **payload}
    request = urllib.request.Request(f'{OLLAMA_URL}{path}', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'}, method='POST')
    try:
        # The first request after a restart also has to read the model from disk.
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.load(response)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        raise AIUnavailable('AI service unavailable') from e


def warm_up() -> None:
    """Load the model without generating anything. Failure is fine: lookups report it later."""
    try:
        call_ollama('/api/generate', {})
    except AIUnavailable:
        pass


def ask(prompt: str, schema: dict, max_tokens: int) -> dict:
    response = call_ollama('/api/chat', {
        'think': False, 'format': schema, 'messages': [{'role': 'user', 'content': prompt}],
        'options': {'temperature': 0, 'num_predict': max_tokens}})
    try:
        reply = json.loads(response['message']['content'])
    except (KeyError, TypeError, ValueError) as e:
        raise AIUnavailable('AI returned an invalid response') from e
    if not isinstance(reply, dict):
        raise AIUnavailable('AI returned an invalid response')
    return reply


def items_schema(name: str, count: int, max_items: int, properties: dict) -> dict:
    properties = {**properties, 'id': {'type': 'integer', 'enum': list(range(1, count + 1))}}
    return {'type': 'object', 'required': [name], 'properties': {name: {
        'type': 'array', 'minItems': 1, 'maxItems': min(count, max_items),
        'items': {'type': 'object', 'required': list(properties), 'properties': properties}}}}


def pick_common(word: str, definitions: list[dict]) -> list[dict]:
    """Step 1: choose the everyday senses only. Estimated usage lets us drop the ones that only pad the list."""
    if len(definitions) == 1:
        return definitions
    prompt = f'''You are an experienced English teacher and lexicographer.
Dictionary senses of "{word}":
{list_definitions(definitions)}

Which senses does an intermediate learner meet most often in modern everyday English?
List up to 5 candidates, most frequent first. For each one:
- phrase: a short typical phrase with "{word}".
- part_of_speech: what "{word}" is in that phrase.
- meaning: what "{word}" means in that phrase, in a few plain English words.
- share: out of 100 times this learner sees "{word}", how many times does it have that meaning?
- id: the dictionary sense whose wording says the same as your meaning, with the same part of speech.
Obsolete, technical, regional or slang senses have a share of 0 to 2. Do not list two senses that mean nearly the same thing.'''
    schema = items_schema('senses', len(definitions), 5, {
        'phrase': {'type': 'string'},
        'meaning': {'type': 'string'},
        'part_of_speech': {'type': 'string', 'enum': sorted({d['partOfSpeech'] for d in definitions})},
        'share': {'type': 'integer', 'minimum': 0, 'maximum': 100}})
    senses = ask(prompt, schema, 600).get('senses')
    chosen = {}
    for sense in senses if isinstance(senses, list) else []:
        if not isinstance(sense, dict):
            continue
        number = sense.get('id')
        if type(number) is not int or not 1 <= number <= len(definitions):
            continue
        share = sense.get('share')
        # A phrase in another part of speech means the model matched the wrong definition.
        if sense.get('part_of_speech') != definitions[number - 1]['partOfSpeech']:
            continue
        if type(share) is int and number not in chosen:
            chosen[number] = share
    ranked = sorted(chosen, key=chosen.get, reverse=True)
    common = [number for number in ranked if chosen[number] >= MIN_SHARE] or ranked[:1] or [1]
    return [definitions[number - 1] for number in common[:MAX_MEANINGS]]


def translate(word: str, definitions: list[dict]) -> list[dict]:
    """Step 2: write Chinese for the chosen senses only."""
    prompt = f'''你是台灣的英文老師，學生的程度是中級。英文單字：{word}

字典定義：
{list_definitions(definitions)}

請為上面每一個定義各寫一筆：
- id：定義的編號。
- zh：簡短的中文意思，像英漢字典一樣，不要解釋。
- example_en：一句自然的英文例句，必須用到 {word}，而且詞性和意思都要符合這個定義。
- example_zh：這句例句通順的中文翻譯。
中文一律使用台灣的繁體中文與台灣用語。'''
    text = {'type': 'string'}
    schema = items_schema('meanings', len(definitions), len(definitions),
                          {'zh': text, 'example_en': text, 'example_zh': text})
    return parse_meanings(ask(prompt, schema, 900).get('meanings'), definitions)


def parse_meanings(items, definitions: list[dict]) -> list[dict]:
    """Keep only meanings tied to a real definition and actually written in Chinese."""
    meanings, used = [], set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        number = item.get('id')
        zh, example_en, example_zh = (str(item.get(key) or '').strip()
                                      for key in ('zh', 'example_en', 'example_zh'))
        if type(number) is not int or not 1 <= number <= len(definitions) or number in used:
            continue
        if not is_traditional(zh):
            continue
        if not example_en or CJK.search(example_en) or not is_traditional(example_zh):
            example_en = example_zh = ''
        used.add(number)
        meanings.append({**definitions[number - 1], 'zh': zh,
                         'example_en': example_en, 'example_zh': example_zh})
    if not meanings:
        raise AIUnavailable('AI returned no usable Chinese')
    return meanings


def explain_in_chinese(dictionary: dict) -> dict:
    word = dictionary['word']
    common = pick_common(word, select_definitions(dictionary))
    return {'model': MODEL, 'meanings': translate(word, common)}
