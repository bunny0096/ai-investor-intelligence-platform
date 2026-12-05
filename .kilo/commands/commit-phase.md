Commit the completed phase of the AI-Powered Investor Intelligence Platform as a clean Conventional Commit and push it to origin main.

Steps (in order):
1. Run `git status` and `git diff` to see exactly what changed in this phase. If there are no changes, stop and say so.
2. Safety check:
   - Confirm `.env` and secret files are ignored: `git check-ignore -v .env .env.local`
   - Scan the diff for hardcoded secrets (API keys, tokens, passwords, connection strings). If any are present, STOP and list them instead of committing.
   - Confirm `data/raw_pdfs/*.pdf` and `data/markdown/*.md` are not staged.
3. Stage only the files that belong to the completed phase (`git add <path>` per file or directory). Do not blanket-stage unrelated work-in-progress files; leave them untracked and say which ones you left out.
4. Write a Conventional Commit message describing the phase work, format: `type(scope): summary`, for example:
   - `feat(phase-4): implement semantic chunking with ollama embeddings`
   - `feat(ingestion): add SEC filing parser pipeline`
   - `fix(retrieval): correct pinecone namespace handling`
   - `chore(docker): add docker-compose service for frontend`
   Use a Conventional Commit prefix (feat, fix, docs, refactor, test, chore) and a scope that references the phase number or module. Keep the summary under 72 characters; add a body only if the phase needs context.
5. Commit with that message (`git commit`).
6. Push to the remote: `git push origin main`.
7. Verify and report: run `git status` (working tree should be clean), `git log --oneline -3`, and confirm the push succeeded. Report the commit hash and the full commit message.

Rules:
- One phase = one commit. Do not bundle unrelated changes.
- Never commit `.env`, secrets, `node_modules/`, `__pycache__/`, or large data files.
- If the push fails (e.g., the remote has new commits), stop and report the error; do not force-push.
