"""WordMate AI FastAPI app — dictionary, saved vocabulary, and quizzes."""
import json
import sqlite3
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import ai
from app.database import (delete_word, get_ai_explanation, get_ai_explanations, get_recent_answers,
                          get_word_by_id, get_words, init_db, save_ai_explanation, save_quiz_answer, save_word)
from app.dictionary import DictionaryNotFound, DictionaryUnavailable, decode_saved, first_definition, lookup_word, validate_explanation

from app.quiz import OPTION_COUNT, RECENT_ANSWERS, build_candidate, find_example, make_question


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title='WordMate AI', version='1.0.0', lifespan=lifespan)


# Far above real entries: "set", with 91 definitions, is about 10 KB.
MAX_EXPLANATION_LENGTH = 200_000


# The GPU handles one word at a time; waiting requests then find the cached result.
ai_lock = Lock()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)


class VocabularyRequest(BaseModel):
    word: str = Field(min_length=1, max_length=80)


class SaveWordRequest(BaseModel):
    word: str = Field(min_length=1, max_length=80)
    explanation: str = Field(min_length=1, max_length=MAX_EXPLANATION_LENGTH)


class QuizAnswerRequest(BaseModel):
    question_id: int = Field(gt=0)
    answer: str = Field(min_length=1, max_length=80)


@app.get('/', include_in_schema=False)
def home():
    return FileResponse(Path(__file__).resolve().parent / 'static' / 'index.html')


@app.get('/health')
def health_check():
    return {'status': 'healthy', 'service': 'wordmate-ai'}


@app.post('/chat')
def chat(request: ChatRequest):
    """Optional Ollama chat retained for backwards compatibility; dictionary does not use it."""
    payload = {'model': 'gemma3:1b', 'messages': [{'role': 'user', 'content': request.message}], 'stream': False}
    req = urllib.request.Request('http://ollama:11434/api/chat',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            data = json.load(response)
        return {'model': data['model'], 'reply': data['message']['content']}
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, TypeError, ValueError) as e:
        raise HTTPException(502, 'Ollama unavailable or returned an invalid response') from e


def look_up(word: str) -> dict:
    word = word.strip()
    if not word:
        raise HTTPException(422, 'Word cannot be empty')
    try:
        return lookup_word(word)
    except DictionaryNotFound as e:
        raise HTTPException(404, str(e)) from e
    except DictionaryUnavailable as e:
        raise HTTPException(502, str(e)) from e


@app.post('/vocabulary/explain')
def explain_vocabulary(request: VocabularyRequest):
    data = look_up(request.word)
    return {'word': data['word'], 'dictionary': data,
            'explanation': json.dumps(data, ensure_ascii=False)}


@app.post('/ai/warmup', status_code=202)
def warm_up_ai(background_tasks: BackgroundTasks):
    """Called when the page opens, so the model is loading before the first lookup."""
    background_tasks.add_task(ai.warm_up)
    return {'message': 'AI is loading'}


@app.post('/vocabulary/chinese')
def explain_vocabulary_in_chinese(request: VocabularyRequest):
    """AI-written Chinese for the common meanings. Slow the first time, then served from SQLite."""
    cached = get_ai_explanation(request.word, ai.VERSION)
    if cached:
        return cached
    data = look_up(request.word)
    with ai_lock:
        cached = get_ai_explanation(request.word, ai.VERSION)
        if cached:
            return cached
        try:
            result = ai.explain_in_chinese(data)
        except ai.AIUnavailable as e:
            raise HTTPException(503, str(e)) from e
        save_ai_explanation(request.word, ai.VERSION, result)
    return result


@app.post('/vocabulary/save')
def save_vocabulary(request: SaveWordRequest):
    word = request.word.strip()
    if not word:
        raise HTTPException(422, 'Word cannot be empty')
    parsed = validate_explanation(request.explanation)
    if not parsed or not first_definition(parsed):
        raise HTTPException(422, 'Expected structured dictionary explanation')
    if parsed['word'].strip().casefold() != word.casefold():
        raise HTTPException(422, 'Word does not match dictionary explanation')
    try:
        word_id = save_word(word, json.dumps(parsed, ensure_ascii=False))
    except sqlite3.IntegrityError as e:
        raise HTTPException(409, 'This word is already saved') from e
    return {'id': word_id, 'word': word, 'message': 'Word saved successfully'}


@app.get('/vocabulary/saved')
def saved_vocabulary():
    chinese = get_ai_explanations(ai.VERSION)
    return {'words': [{**item, 'dictionary': decode_saved(item['explanation']),
                       'chinese': chinese.get(item['word'].strip().casefold())}
                      for item in get_words()]}


@app.delete('/vocabulary/{word_id}')
def delete_vocabulary(word_id: int):
    if not delete_word(word_id):
        raise HTTPException(404, 'Saved word not found')
    return {'id': word_id, 'message': 'Word deleted successfully'}


@app.get('/quiz/question')
def get_quiz_question(asked: list[int] = Query(default=[])):
    """`asked` lists the question ids already used this round, so no word repeats."""
    chinese = get_ai_explanations(ai.VERSION)
    candidates = [candidate for item in get_words()
                  if (candidate := build_candidate(item, chinese.get(item['word'].strip().casefold())))]
    if len(candidates) < OPTION_COUNT:
        raise HTTPException(400, 'At least 4 valid saved words are required')
    question = make_question(candidates, set(asked), get_recent_answers(RECENT_ANSWERS))
    return question or {'finished': True}


@app.post('/quiz/answer')
def check_quiz_answer(request: QuizAnswerRequest):
    item = get_word_by_id(request.question_id)
    if item is None:
        raise HTTPException(404, 'Question not found')
    correct_answer = item['word']
    answer = request.answer.strip().casefold()
    correct = answer == correct_answer.strip().casefold()
    save_quiz_answer(request.question_id, correct)
    chosen = None if correct else next(
        (word for word in get_words() if word['word'].strip().casefold() == answer), None)
    return {'correct': correct, 'correct_answer': correct_answer,
            'correct_example': find_example(item, get_ai_explanation(correct_answer, ai.VERSION)),
            'chosen_example': chosen and find_example(chosen, get_ai_explanation(chosen['word'], ai.VERSION))}
