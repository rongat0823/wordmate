import json

import pytest
from fastapi.testclient import TestClient

from app import ai, database, main

DICTIONARY = {'word': 'book', 'phonetic': '', 'source': 'test', 'meanings': [
    {'partOfSpeech': 'noun', 'definitions': [{'definition': 'Bound pages.', 'example': ''},
                                             {'definition': 'A betting record.', 'example': ''}]},
    {'partOfSpeech': 'verb', 'definitions': [{'definition': 'To reserve.', 'example': ''}]}]}
RESULT = {'model': 'test', 'meanings': [{'partOfSpeech': 'verb', 'definition': 'To reserve.', 'zh': '預訂',
                                         'example_en': 'Book a room.', 'example_zh': '訂一間房。'}]}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, 'DB_PATH', tmp_path / 'vocabulary.db')
    monkeypatch.setattr(main, 'lookup_word', lambda word: {**DICTIONARY, 'word': word})
    with TestClient(main.app) as test_client:
        yield test_client


def sense(number, share, part='noun'):
    return {'phrase': 'x', 'meaning': 'x', 'part_of_speech': part, 'share': share, 'id': number}


@pytest.mark.parametrize('senses, expected', [
    ([sense(1, 30), sense(3, 60, 'verb')], ['To reserve.', 'Bound pages.']),      # most used first
    ([sense(1, 60), sense(2, 5)], ['Bound pages.']),                              # rare one dropped
    ([sense(3, 90), sense(1, 40)], ['Bound pages.']),                             # wrong part of speech
    ([sense(1, 50), sense(1, 40), sense(99, 80), 'junk'], ['Bound pages.']),      # repeats and bad ids
    ([sense(2, 3)], ['A betting record.']),                                       # never empty
    (None, ['Bound pages.']),
])
def test_pick_common(monkeypatch, senses, expected):
    monkeypatch.setattr(ai, 'ask', lambda *args: {'senses': senses})
    picked = ai.pick_common('book', ai.select_definitions(DICTIONARY))
    assert [item['definition'] for item in picked] == expected


def test_select_definitions_covers_every_part_of_speech():
    long = {'meanings': [
        {'partOfSpeech': 'noun', 'definitions': [{'definition': f'n{i}'} for i in range(90)]},
        {'partOfSpeech': 'verb', 'definitions': [{'definition': f'v{i}'} for i in range(5)]}]}
    names = [item['definition'] for item in ai.select_definitions(long)]
    assert len(names) == ai.MAX_DEFINITIONS
    assert names == [f'n{i}' for i in range(35)] + [f'v{i}' for i in range(5)]


def test_parse_meanings_rejects_simplified_and_untranslated():
    definitions = ai.select_definitions(DICTIONARY)
    item = {'example_en': 'I read a book.', 'example_zh': '我讀了一本書。'}
    meanings = ai.parse_meanings([
        {**item, 'id': 1, 'zh': '書'},
        {**item, 'id': 2, 'zh': 'betting record'},
        {**item, 'id': 3, 'zh': '預訂', 'example_zh': '他的职业。'},
    ], definitions)
    assert [m['zh'] for m in meanings] == ['書', '預訂']
    assert meanings[0]['example_zh'] == '我讀了一本書。'
    assert meanings[1]['example_en'] == meanings[1]['example_zh'] == ''
    with pytest.raises(ai.AIUnavailable):
        ai.parse_meanings([{**item, 'id': 1, 'zh': '职业'}], definitions)


def test_unreachable_model_raises(monkeypatch):
    monkeypatch.setattr(ai, 'OLLAMA_URL', 'http://127.0.0.1:1')
    with pytest.raises(ai.AIUnavailable):
        ai.explain_in_chinese(DICTIONARY)


def test_chinese_is_generated_once_and_listed(client, monkeypatch):
    calls = []
    monkeypatch.setattr(ai, 'explain_in_chinese', lambda data: calls.append(data['word']) or RESULT)
    saved = client.post('/vocabulary/save', json={
        'word': 'book', 'explanation': client.post('/vocabulary/explain', json={'word': 'book'}).json()['explanation']})
    assert saved.status_code == 200
    assert client.get('/vocabulary/saved').json()['words'][0]['chinese'] is None
    for word in ('book', ' BOOK '):
        response = client.post('/vocabulary/chinese', json={'word': word})
        assert response.status_code == 200 and response.json() == RESULT
    assert calls == ['book']
    assert client.get('/vocabulary/saved').json()['words'][0]['chinese'] == RESULT
    monkeypatch.setattr(ai, 'VERSION', 'newer')
    client.post('/vocabulary/chinese', json={'word': 'book'})
    assert calls == ['book', 'book']


def test_ai_failure_is_not_cached_and_dictionary_still_works(client, monkeypatch):
    def fail(data):
        raise ai.AIUnavailable('off')
    monkeypatch.setattr(ai, 'explain_in_chinese', fail)
    assert client.post('/vocabulary/chinese', json={'word': 'book'}).status_code == 503
    assert client.post('/vocabulary/explain', json={'word': 'book'}).status_code == 200
    monkeypatch.setattr(ai, 'explain_in_chinese', lambda data: RESULT)
    assert client.post('/vocabulary/chinese', json={'word': 'book'}).status_code == 200


def test_chinese_rejects_blank_word(client):
    assert client.post('/vocabulary/chinese', json={'word': '  '}).status_code == 422


def test_warm_up_uses_the_same_context_and_ignores_failure(client, monkeypatch):
    sent = []

    def fail(request, timeout):
        sent.append(json.loads(request.data))
        raise OSError('off')
    monkeypatch.setattr(ai.urllib.request, 'urlopen', fail)
    assert client.post('/ai/warmup').status_code == 202
    with pytest.raises(ai.AIUnavailable):
        ai.explain_in_chinese(DICTIONARY)
    warm, lookup = sent
    for key in ('model', 'keep_alive'):
        assert warm[key] == lookup[key]
    assert warm['options']['num_ctx'] == lookup['options']['num_ctx']
