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


def test_weak_words_come_first_and_known_words_last():
    words = [quiz.build_candidate({'id': n, 'word': word, 'explanation': ''}, chinese((word * 2, 'x')))
             for n, word in enumerate(('known', 'fresh', 'weak', 'mixed'), 1)]
    recent = {1: [True] * 5, 3: [False, False, True], 4: [True, True, False]}
    order = []
    while question := quiz.make_question(words, set(order), recent):
        order.append(question['question_id'])
    assert order == [3, 2, 4, 1]


def test_answers_are_recorded_reordered_and_deleted_with_the_word(client):
    ids = {word: database.save_word(word, dictionary(word, 'A meaning.'))
           for word in ('apple', 'banana', 'cherry', 'grape', 'lemon')}

    def answer(word, value):
        return client.post('/quiz/answer', json={'question_id': ids[word], 'answer': value}).json()['correct']

    assert answer('cherry', 'apple') is False
    for word in ('apple', 'banana', 'grape', 'lemon'):
        assert answer(word, word.upper()) is True
    assert client.get('/quiz/question').json()['question_id'] == ids['cherry']
    for _ in range(6):
        answer('cherry', 'cherry')
    assert database.get_recent_answers(5)[ids['cherry']] == [True] * 5   # the old mistake has aged out
    assert client.get('/quiz/question').json()['question_id'] != ids['cherry']

    assert client.post('/quiz/answer', json={'question_id': 999, 'answer': 'x'}).status_code == 404
    client.delete(f"/vocabulary/{ids['apple']}")
    recent = database.get_recent_answers(5)
    assert ids['apple'] not in recent and 999 not in recent and len(recent) == 4


def test_find_example_prefers_ai_then_dictionary_then_empty():
    explanation = json.dumps({'word': 'run', 'meanings': [{'partOfSpeech': 'verb', 'definitions': [
        {'definition': 'To move.', 'example': ''}, {'definition': 'To flow.', 'example': 'Water runs.'}]}]})
    item = {'id': 1, 'word': 'run', 'explanation': explanation}
    with_ai = chinese(('跑', 'To move.'), ('經營', 'To manage.'))
    with_ai['meanings'][1].update(example_en='She runs a shop.', example_zh='她經營一家店。')
    assert quiz.find_example(item, with_ai) == {
        'word': 'run', 'zh': '經營', 'example_en': 'She runs a shop.', 'example_zh': '她經營一家店。'}
    # A dictionary sentence can show another meaning, so it is not paired with the Chinese one.
    dictionary_only = {'word': 'run', 'zh': '', 'example_en': 'Water runs.', 'example_zh': ''}
    assert quiz.find_example(item, chinese(('跑', 'To move.'))) == dictionary_only
    assert quiz.find_example(item, None) == dictionary_only
    assert quiz.find_example({**item, 'explanation': 'old text'}, chinese(('跑', 'x'))) == {
        'word': 'run', 'zh': '跑', 'example_en': '', 'example_zh': ''}


def test_answer_returns_examples_for_both_words(client):
    ids = {word: database.save_word(word, dictionary(word, 'A meaning.')) for word in ('apple', 'banana')}
    for word, zh in (('apple', '蘋果'), ('banana', '香蕉')):
        content = chinese((zh, 'A fruit.'))
        content['meanings'][0].update(example_en=f'I ate the {word}.', example_zh=f'我吃了{zh}。')
        database.save_ai_explanation(word, ai.VERSION, content)

    def answer(value):
        return client.post('/quiz/answer', json={'question_id': ids['apple'], 'answer': value}).json()

    wrong = answer('Banana')
    assert wrong['correct_example']['example_zh'] == '我吃了蘋果。'
    assert wrong['chosen_example'] == {
        'word': 'banana', 'zh': '香蕉', 'example_en': 'I ate the banana.', 'example_zh': '我吃了香蕉。'}
    right = answer('apple')
    assert right['correct_example']['word'] == 'apple' and right['chosen_example'] is None
    assert answer('not saved')['chosen_example'] is None
