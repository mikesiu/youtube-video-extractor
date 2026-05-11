# Coding Standards

## General
- Write code for maintainability first
- Prefer explicitness over magic
- Keep modules small and cohesive
- Avoid premature optimization

## Python
- Use type hints for public functions
- Prefer Pydantic schemas for API payloads
- Keep route handlers thin
- Move business logic into services
- Use clear exception handling
- Avoid deeply nested logic
- Prefer small helper functions over giant handlers

## TypeScript / Frontend
- Prefer typed props and reusable components
- Keep API access centralized
- Avoid duplicating types across files
- Prefer small components with clear responsibilities

## Project-specific rules
- Every output preserves `[hh:mm:ss]` timestamps from the transcript
- Q&A must refuse out-of-scope questions verbatim with the sentinel sentence in `docs/build-spec.md`
- Keep provider interfaces (ASR, LLM) swappable
- Never persist or log a user-supplied OpenAI API key in the DB or application logs; user-owned localStorage / credentials file is allowed when documented
- Save transcripts and summaries through the DB layer; Q&A is stateless

## Before finishing a task
- Run relevant tests
- Check for obvious errors
- Confirm affected endpoints or UI still work
- Summarize what changed and what remains TODO