# WordMate

An English vocabulary learning MVP built with **FastAPI, SQLite, Docker, and vanilla JavaScript**. Look up structured English dictionary definitions, save words, and practice four-choice quizzes.

## Features

- **Dictionary** — English definitions grouped by actual parts of speech, sourced from [Free Dictionary API](https://dictionaryapi.dev/). Examples appear when the source provides them; missing examples are not fabricated.
- **My Words** — Save words with case-insensitive duplicate prevention, expand/collapse explanations, and delete saved items.
- **Quiz** — Four-choice questions using the common Chinese meaning picked by the AI (or an English definition when there is none). The answer is blanked out of the hint, and each word is asked once per round. Every answer is stored, and words you recently got wrong come first. After answering, you see an example sentence for the correct word and for the one you chose by mistake.
- **Optional** legacy `/chat` Ollama endpoint; dictionary lookups do not require Ollama.

- **Chinese help (AI)** — A local model (`qwen3:8b` through Ollama) picks up to three everyday meanings and writes Traditional Chinese translations and example sentences. Results are cached in SQLite and labelled as AI-generated. The full English definitions are shown only when no Chinese is available, for example when the AI is off.

## Architecture

```
Browser (HTML/CSS/JS)
    |  REST JSON
FastAPI (api container)
    |-- SQLite (/data/vocabulary.db, named Docker volume)
    |-- HTTPS --> Free Dictionary API (dictionaryapi.dev)
    `-- optional --> Ollama /api/chat (compose.ai.yaml, NVIDIA GPU)
```

## Run

Requirements: Docker Desktop / Docker Compose. Port 8001 must be available. Internet access is required to look up dictionary entries.

```bash
docker compose up -d --build
```

Open **http://localhost:8001/**. Swagger docs: **http://localhost:8001/docs**. Health: **http://localhost:8001/health**.

This starts the app without AI. To add Chinese help, you need an NVIDIA GPU with about 6 GB of free memory:

```bash
docker volume create ai-model-serving_ollama_data   # no effect if it already exists
echo 'COMPOSE_FILE=compose.yaml:compose.ai.yaml' > .env   # plain "docker compose" now includes Ollama
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:8b     # about 5 GB, once
```

Set `WORDMATE_MODEL` or `OLLAMA_URL` on the `api` service to use another model or server. Opening the page loads the model in the background, and it stays in GPU memory (about 6 GB) for 30 minutes after the last use; change this with `OLLAMA_KEEP_ALIVE_TIME`. A new word then takes 4-8 seconds. The first load after a reboot can take about a minute.

For local code hot reload, add the development file (leave out `compose.ai.yaml` if you do not use AI):

```bash
docker compose -f compose.yaml -f compose.ai.yaml -f compose.dev.yaml up -d --build
```

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health |
| POST | `/vocabulary/explain` | Lookup dictionary JSON (`word`) |
| POST | `/vocabulary/chinese` | AI-written Chinese for common meanings (`word`); 503 when AI is off |
| POST | `/ai/warmup` | Start loading the AI model in the background |
| POST | `/vocabulary/save` | Save `word` and structured `explanation` |
| GET | `/vocabulary/saved` | List saved words |
| DELETE | `/vocabulary/{id}` | Remove saved word |
| GET | `/quiz/question` | Four-choice question (min 4 words); repeat `asked=<id>` to skip used words, `finished` when none are left |
| POST | `/quiz/answer` | Evaluate and record `question_id`, `answer` |
| POST | `/chat` | Optional Ollama chat |

## Reset only vocabulary test records

The following **permanently removes saved vocabulary** but keeps the SQLite table, named volume, and Ollama models:

```bash
docker compose exec api python -c "from app.database import clear_test_words; print('Deleted:',clear_test_words())"
```

When using dev compose, add `-f compose.yaml -f compose.dev.yaml` before `exec`. **Never use `docker compose down -v` for this purpose** because it removes named volumes.

## Data contract

SQLite stores `explanation` as JSON text with `word`, `meanings[]`, `partOfSpeech`, `definitions[]`, `definition`, and optional `example`. `GET /vocabulary/saved` also returns parsed `dictionary` values and the cached AI result in `chinese` (`null` if none). AI results live in the `ai_explanations` table, separate from saved words, with the model and prompt version that produced them. Old plain-text saves can still be displayed, but new saves require structured JSON: every meaning needs at least one non-empty definition, unknown fields are dropped, and the text is limited to 200,000 characters.

## Limitations

- The public API is third-party and requires connectivity; reliability and licensing should be reviewed before commercial deployment.
- AI translations and examples can be wrong; the English definitions are the reference. The AI can only choose among meanings the dictionary has: for example, the source lacks "location" for *address*.
- Dictionary entries may lack examples or common collocations; the app does not invent them. Collocations are intentionally omitted in this version.
- The score and round on screen reset upon reload; recorded answers stay, and are removed together with their word. Only the order of questions uses them (the last 5 answers per word).
- The quiz API uses saved word IDs rather than authentication/session-bound quiz tokens. Suitable for a personal MVP, not high-stakes testing.
- No login or per-user isolation. Do not expose publicly without access control and additional hardening.

## Test

```bash
python -m pip install -r requirements.txt pytest httpx
python -m pytest -q tests/
```

## Planned extensions

Spaced repetition; account support; dictionary caching; standardized source attribution and licensing.
