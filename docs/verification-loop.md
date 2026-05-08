# Verification Loop

After completing a task, always perform the following:

## Backend changes
1. Run relevant tests
2. Start the backend if needed
3. Verify:
   - GET /api/health
   - GET /api/models
   - any changed endpoint
4. Report:
   - what passed
   - what failed
   - what was fixed
   - what remains

## Frontend changes
1. Run lint or build if configured
2. Start the frontend if needed
3. Verify the changed page or flow
4. Report:
   - what passed
   - what failed
   - what was fixed
   - what remains

## Rules
- Fix straightforward issues before stopping
- Do not claim success without verification
- Be explicit if something was not tested