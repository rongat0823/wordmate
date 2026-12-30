import json

import pytest
from fastapi.testclient import TestClient

from app import ai, database, main, quiz


def dictionary(word, *definitions):
    return json.dumps({'word': word, 'meanings': [
        {'partOfSpeech': 'noun', 'definitions': [{'definition': d, 'example': ''} for d in definitions]}]})


def chinese(*meanings):
    return {'model': 'test', 'meanings': [{'partOfSpeech': 'verb', 'definition': definition, 'zh': zh,
                                           'example_en': '', 'example_zh': ''} for zh, definition in meanings]}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, 'DB_PATH', tmp_path / 'vocabulary.db')
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.mark.parametrize('word, text, expected', [
    ('run', 'To run.', 'To ____.'),
    ('run', 'Act of Running, or runs.', 'Act of ____, or ____.'),
    ('significant', 'That which has significance; a sign.', 'That which has ____; a sign.'),
    ('mortify', 'Causing mortification.', 'Causing ____.'),
    ('take off', 'To take something off.', 'To ____ something ____.'),
    ('go', 'To go to a good place.', 'To ____ to a good place.'),
    ('draft', 'A drawing.', 'A drawing.'),
])
def test_hide_word(word, text, expected):
    assert quiz.hide_word(text, word) == expected


def test_common_chinese_meaning_is_asked_without_leaking():
    item = {'id': 1, 'word': 'run', 'explanation': dictionary('run', 'Something rare.')}
    result = quiz.build_candidate(item, chinese(('跑', 'To run fast.'), ('經營', 'To manage.')))
    assert result['question'] == '哪個單字的意思是「跑」？（verb）'
    assert result['hint'] == 'To ____ fast.'


def test_english_fallback_prefers_a_definition_without_the_word():
    item = {'id': 1, 'word': 'run', 'explanation': dictionary('run', 'To run.', 'To move swiftly.')}
    assert quiz.build_candidate(item, None)['question'] == 'Which word means: To move swiftly.'


def test_legacy_text_still_works():
    item = {'id': 1, 'word': 'old', 'explanation': '1. [adjective] - Not new'}
    assert quiz.build_candidate(item, None)['question'] == 'Which word means: Not new'


def test_word_with_the_same_meaning_is_not_an_option():
    def candidate(number, word, *zh):
        return quiz.build_candidate({'id': number, 'word': word, 'explanation': ''},
                                    chinese(*[(z, 'x') for z in zh]))
    words = [candidate(1, 'big', '大的'), candidate(2, 'large', '寬的', '大的'), candidate(3, 'cat', '貓'),
             candidate(4, 'dog', '狗'), candidate(5, 'sun', '太陽')]
    for _ in range(20):
        question = quiz.make_question(words, asked={2, 3, 4, 5})
        assert sorted(question['options']) == ['big', 'cat', 'dog', 'sun']


def test_round_asks_every_word_once_then_finishes(client):
    for word in ('apple', 'banana', 'cherry', 'grape', 'lemon'):
        database.save_word(word, dictionary(word, f'Meaning of {word}.'))
    database.save_ai_explanation('apple', ai.VERSION, chinese(('蘋果', 'A fruit.')))
    asked, questions = [], {}
    for left in (4, 3, 2, 1, 0):
        data = client.get('/quiz/question', params={'asked': asked}).json()
        assert data['remaining'] == left and len(set(data['options'])) == 4
        asked.append(data['question_id'])
        questions[data['question_id']] = data['question']
    assert len(set(asked)) == 5
    assert '哪個單字的意思是「蘋果」？（verb）' in questions.values()
    assert client.get('/quiz/question', params={'asked': asked}).json() == {'finished': True}
