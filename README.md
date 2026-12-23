# Document Ingestion and Conversational RAG API

Requires Python 3.11 or later.

## Run
    cp .env.example .env        # add the API key
    docker compose up -d
    pip install -r requirements.txt
    uvicorn app.main:app --reload

## Endpoints
    curl -F file=@handbook.pdf -F strategy=fixed localhost:8000/documents
    curl -H 'Content-Type: application/json' \
      -d '{"session_id":"s1","message":"I want to book an interview"}' \
      localhost:8000/chat

## Checks
    pytest && mypy app tests && ruff check .

## Structure
    app/api             routes and dependency wiring
    app/services        chunking, ingestion, RAG, booking
    app/infrastructure  OpenAI, Qdrant, Redis adapters and protocols
    app/db              ORM models
    app/core            settings

## Design
- Chunking: `fixed` (1000 characters, 200 overlap) or `sentence`.
- RAG: the LLM classifies intent, rewrites follow-ups and extracts booking
  fields. Questions then use Qdrant search and a second LLM call.
- Redis holds recent history and partial bookings. SQL holds metadata and
  bookings.

## Not included
Authentication, OCR, slot-conflict checks and per-session locking.
