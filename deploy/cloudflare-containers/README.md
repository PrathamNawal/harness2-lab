# Cloudflare Containers deploy (parked)

Not used right now: Cloudflare Containers need the **Workers Paid** plan, and we chose to stay free
(the agent is shared from Pratham's Mac with `scripts/share.sh` and a free Cloudflare Tunnel instead).

Kept because it is ready to go if that changes. From this folder:

```bash
npm install
npx wrangler login
npx wrangler secret put GROQ_API_KEY
npx wrangler secret put OS_SECURITY_KEY
npx wrangler deploy        # needs Docker running; builds ../../Dockerfile
```

`index.ts` is a Worker that forwards every request to one container running `python -m agent.serve`
on port 8080. Secrets are handed to the container at start-up and never baked into the image.
Type-checks with `wrangler types && tsc`; not deployed or built here yet.
