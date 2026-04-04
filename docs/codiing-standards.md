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
- Every result must be traceable to transcript chunks and timestamps
- Do not implement generic summarization as the final behavior
- Keep provider interfaces swappable
- Keep original transcript and translated transcript separate
- Save important intermediate artifacts where the spec requires

## Before finishing a task
- Run relevant tests
- Check for obvious errors
- Confirm affected endpoints or UI still work
- Summarize what changed and what remains TODO