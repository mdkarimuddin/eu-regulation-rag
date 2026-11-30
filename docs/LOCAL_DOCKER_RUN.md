# Local Docker run (session notes — 30 Nov 2026)

Goal: run `eu-regulation-rag` on the Mac with Docker Desktop + Anthropic API, verify real `/ask` answers with citations, then prepare for a public host and one outside user.

**Status after this session:** local Docker image builds and serves; `/health` OK; live Claude `/ask` answers verified with citations. **Not done:** public URL, browser UI, outside users.

---

## What we did

1. Confirmed Docker Desktop installed and daemon available (`docker` client 29.x, context `desktop-linux`).
2. Confirmed `data/processed/*.jsonl` present (`gdpr.jsonl`, `aiact.jsonl`) for image build-time indexing.
3. Built the image (network needed for `pip` + git install of `llm-eval-harness`):

   ```bash
   cd /Users/mduddin/Downloads/Jobs_CVs/github_repos/eu-regulation-rag
   # Quality local image (sentence-transformers; needs ~2GB RAM at runtime):
   docker build --build-arg PIP_EXTRAS=embeddings,anthropic --build-arg EMBEDDER=st -t eu-regulation-rag .
   # Lite / Render Free default (hashing embedder, fits 512MB):
   # docker build -t eu-regulation-rag .
   ```

   Build completed successfully (~3–4 minutes on this machine with the ST args used that day).

4. First run **without** `ANTHROPIC_API_KEY` → `/health` and `/ask` returned `LLMError` / HTTP 503. Expected.
5. Created an Anthropic **API key** in the Claude Console (not Workload Identity Federation — that path is for GitHub Actions / cloud OIDC later).
6. Added Console **billing credit** and set a low **monthly spend limit** (~€5 / ~$5) for a personal demo.
7. Ran with the key forwarded from the shell:

   ```bash
   export ANTHROPIC_API_KEY='sk-ant-...'   # do not commit; do not paste into chat
   docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY --name eurag-local eu-regulation-rag
   ```

8. Verified API (no browser UI yet — FastAPI only):

   ```bash
   curl -s http://127.0.0.1:8000/health
   # {"status":"ok","chunks":402,"embedder":"BAAI/bge-small-en-v1.5"}
   ```

9. Manual `/ask` checks (all returned cited answers):

   | Question | Observed |
   |---|---|
   | Breach notification deadline | ~72 hours; cited `gdpr-art-33` |
   | Max fine for basic principles / consent | up to €20M or 4% turnover; cited `gdpr-art-83` |
   | Child consent age | 16 (Member States may lower to 13); cited `gdpr-art-8` |
   | What is a high-risk AI system | Article 6 routes (Annex I / Annex III); cited `aiact-art-6` |

---

## How to start again later

```bash
# Docker Desktop must be running (whale icon steady)
export ANTHROPIC_API_KEY='sk-ant-...'

cd /Users/mduddin/Downloads/Jobs_CVs/github_repos/eu-regulation-rag
# rebuild only if Dockerfile / data / src changed
# docker build -t eu-regulation-rag .

docker rm -f eurag-local 2>/dev/null
docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY --name eurag-local eu-regulation-rag
```

Health: open http://127.0.0.1:8000/health in a browser, or `curl` as above.

Ask (Terminal — there is no clickable chat UI yet):

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Within how many hours must a controller notify the supervisory authority of a personal data breach?"}'
```

Stop: `Ctrl+C` in the run terminal, or `docker rm -f eurag-local`.

---

## Clarifications from this session

- **Docker Desktop app vs this API:** clicking Docker Desktop does not open the RAG product. The product is an HTTP API on port **8000**.
- **Workload identity** screen in Claude Console is not needed for local runs. Use **API keys** + **Spend limits** + **Billing**.
- **Claude.ai Pro chat** ≠ API credit. API needs Console billing.
- Do **not** put the API key in the image, Dockerfile, git, or chat logs.

---

## Next steps (not done)

1. Optional refuse test: ask something off-corpus (e.g. capital of Finland) and confirm abstention / NOT_FOUND behaviour.
2. Add a tiny browser UI (HTML or Streamlit) that POSTs to `/ask` so a non-dev can click.
3. Deploy the **same image** to Render or Fly.io with `ANTHROPIC_API_KEY` as a host secret (see `docs/DEPLOY.md`).
4. Invite **one** colleague/friend; collect feedback; note “outside user” in README only after they actually use it.
5. Only then claim a live URL on the CV / LinkedIn — still as a personal demo, not customer production.

See also: `docs/DEPLOY.md`.
