# Deployment (public host — not done yet)

**Repo:** https://github.com/mdkarimuddin/eu-regulation-rag  
**Local Docker gate (done 30 Nov 2026):** image builds and serves with Anthropic; see `docs/LOCAL_DOCKER_RUN.md`.  
**Recommended host:** [Render](https://render.com) Free Web Service (Docker).

### Memory (why Free deploy OOM’d)
Render **Free / Starter = 512MB**. Loading `sentence-transformers` (`bge-small`) exceeds that → *Ran out of memory (used over 512MB)*.

Default Dockerfile is therefore **lite**: `EURAG_EMBEDDER=hashing`, install `.[anthropic]` only (no ST). Good enough for a public demo + Anthropic answers; retrieval quality is below the published hybrid recall@5 = 0.947 (that number needs the `st` index).

For the full ST model on Render, use a **2GB** plan and build with:

```bash
docker build --build-arg PIP_EXTRAS=embeddings,anthropic --build-arg EMBEDDER=st -t eu-regulation-rag .
```

(Or set those as Docker build-args in Render.)

## Render (click path)

1. Push latest Dockerfile (`PORT`-aware CMD), `docs/LOCAL_DOCKER_RUN.md`, and README status updates to `main` if they are only local.
2. Sign in at https://dashboard.render.com → **New** → **Web Service**.
3. Connect GitHub → select **mdkarimuddin/eu-regulation-rag**.
4. Settings:
   - Language / runtime: **Docker**
   - Branch: `main`
   - Region: closest EU (e.g. Frankfurt) if offered
   - Instance: **Free**
   - Health check path: `/health`
5. Environment → **Add**: `ANTHROPIC_API_KEY` = your `sk-ant-...` (mark secret). Do not put the key in the repo.
6. Deploy. First build pulls embeddings deps and builds the index — can take several minutes.
7. From your phone (not only localhost): open `https://<service>.onrender.com/health`, then:

   ```bash
   curl -s -X POST https://<service>.onrender.com/ask \
     -H 'Content-Type: application/json' \
     -d '{"question":"Within how many hours must a controller notify the supervisory authority of a personal data breach?"}'
   ```

8. Only after that works: put the live URL in the README. Free tier spins down after ~15 min idle; first request after sleep is slow.

Leave `EURAG_INGEST_TOKEN` unset unless you need `/ingest`. Keep the Anthropic monthly spend limit low (~€5). `/ask` has no auth — do not share widely without a rate limit or invite gate.

## Generic checklist (any host)

1. Commit `data/processed/*.jsonl` so the Docker build can index it.
2. Build and run locally first: `docker build -t eu-regulation-rag . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY eu-regulation-rag`
3. On the host, set `ANTHROPIC_API_KEY` as a secret.
4. Put the live URL in the README only after `/health` and one real `/ask` work from outside your network.

To use Postgres instead of files: `docker compose up -d db`, then
`EURAG_PG_DSN=postgresql://postgres:eurag@localhost:5432/eurag eurag build-index --embedder st --pg-dsn $EURAG_PG_DSN`.
