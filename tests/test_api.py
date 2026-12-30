import json

import pytest
from fastapi.testclient import TestClient
from app import main, database


def test_vocabulary_quiz_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(database, 'DB_PATH', tmp_path / 'vocabulary.db')
    mock_data = lambda word: {'word': word, 'phonetic': '', 'source': 'test',
                              'meanings': [{'partOfSpeech': 'noun', 'definitions': [
                                  {'definition': f'The meaning of {word}', 'example': ''}]}]}
    monkeypatch.setattr(main, 'lookup_word', mock_data)
    with TestClient(main.app) as client:
        assert client.get('/health').status_code == 200
        for word in ('apple', 'audacity', 'implement', 'significant'):
            lookup = client.post('/vocabulary/explain', json={'word': word})
            assert lookup.status_code == 200, lookup.text
            body = lookup.json()
            assert body['dictionary']['meanings'][0]['partOfSpeech'] == 'noun'
            saved = client.post('/vocabulary/save', json={'word':word, 'explanation':body['explanation']})
            assert saved.status_code == 200, saved.text
        duplicated = client.post('/vocabulary/save', json={'word':'APPLE','explanation':json.dumps(mock_data('APPLE'))})
        assert duplicated.status_code == 409
        saved = client.get('/vocabulary/saved').json()['words']
        assert len(saved) == 4 and all(item['dictionary'] for item in saved)
        question = client.get('/quiz/question')
        assert question.status_code == 200, question.text
        data = question.json()
        assert len(data['options']) == 4
        word = next(item['word'] for item in saved if item['id'] == data['question_id'])
        assert client.post('/quiz/answer',json={'question_id':data['question_id'],'answer':word}).json()['correct']
        assert not client.post('/quiz/answer',json={'question_id':data['question_id'],'answer':'wrong'}).json()['correct']
        assert client.delete(f'/vocabulary/{saved[0]["id"]}').status_code == 200
        assert len(client.get('/vocabulary/saved').json()['words']) == 3
        assert client.get('/quiz/question').status_code == 400
        assert database.clear_test_words() == 3
        assert client.get('/vocabulary/saved').json()['words'] == []


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, 'DB_PATH', tmp_path / 'vocabulary.db')
    with TestClient(main.app) as test_client:
        yield test_client


def entry(word='bad', **overrides):
    return {'word': word, 'phonetic': '', 'source': 'test', 'meanings': [
        {'partOfSpeech': 'noun', 'definitions': [{'definition': 'A thing.', 'example': ''}]}], **overrides}


def test_health(client):
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json() == {'status': 'healthy', 'service': 'wordmate-ai'}


@pytest.mark.parametrize('word', ['', '   ', 'x' * 81])
def test_explain_rejects_invalid_word(client, word):
    assert client.post('/vocabulary/explain', json={'word': word}).status_code == 422


@pytest.mark.parametrize('error, status', [
    (main.DictionaryNotFound, 404), (main.DictionaryUnavailable, 502)])
def test_explain_maps_dictionary_errors(client, monkeypatch, error, status):
    def fail(word):
        raise error('nope')
    monkeypatch.setattr(main, 'lookup_word', fail)
    assert client.post('/vocabulary/explain', json={'word': 'apple'}).status_code == status


@pytest.mark.parametrize('explanation', [
    'plain text',
    '[]',
    '[' * 100_000,
    json.dumps(entry(meanings=[])),
    json.dumps(entry(meanings=[1])),
    json.dumps(entry(meanings=[{'definitions': None}])),
    json.dumps(entry(meanings=[{'definitions': ['x']}])),
    json.dumps(entry(meanings=[{'definitions': [{'definition': '   '}]}])),
    json.dumps(entry(meanings=entry()['meanings'] + [None])),
    json.dumps(entry(phonetic='\ud800')),
    json.dumps(entry(word='other')),
    json.dumps(entry(phonetic='x' * main.MAX_EXPLANATION_LENGTH)),
])
def test_save_rejects_invalid_explanation(client, explanation):
    response = client.post('/vocabulary/save', json={'word': 'bad', 'explanation': explanation})
    assert response.status_code == 422, response.text
    assert client.get('/vocabulary/saved').json()['words'] == []


def test_save_keeps_dictionary_and_drops_unknown_fields(client):
    explanation = json.dumps(entry('café', junk='x'), ensure_ascii=False)
    assert client.post('/vocabulary/save', json={'word': 'café', 'explanation': explanation}).status_code == 200
    assert client.get('/vocabulary/saved').json()['words'][0]['dictionary'] == entry('café')


def test_legacy_plain_text_is_still_listed(client):
    database.save_word('old', '1. [noun] - An old meaning')
    saved = client.get('/vocabulary/saved').json()['words'][0]
    assert saved['dictionary'] is None
    assert saved['explanation'] == '1. [noun] - An old meaning'
