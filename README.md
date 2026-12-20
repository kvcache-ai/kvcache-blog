Official website source for [KVCache.AI](https://kvcache.ai/) — the home of open-source projects and research on KV cache management and LLM serving optimization.

## About KVCache.AI

KVCache.AI advances the state of the art in Large Language Model (LLM) inference optimization. In decoder-only Transformer models, data from diverse modalities can ultimately be transformed into KV cache, making it a central component of modern LLM serving systems. As a result, KV cache has become a key focus for improving inference efficiency through techniques such as caching, scheduling, compression, offloading, and disaggregated serving architectures.

Through open-source projects and academic research, KVCache.ai develops effective, practical, and high-performance solutions for KV cache management and LLM serving optimization. The goal is to make LLM deployment more accessible, efficient, and cost-effective for organizations of all sizes.

### Featured Projects

- **[Mooncake](https://github.com/kvcache-ai/Mooncake)** — A KV cache-centric disaggregated architecture for LLM serving.
- **[KTransformers](https://ktransformers.net/en)** — A CPU/GPU heterogeneous LLM inference and fine-tuning framework for running and tuning 100B+ models on accessible workstation hardware.
- **[AgentENV](https://github.com/kvcache-ai/AgentENV)** — An open-source runtime platform designed for AI Agent applications.

### Tools

- **[KV Cache Size Calculator](/tools/kv-cache-size-calculator/)** — Estimate KV cache capacity for common production LLM families, including DeepSeek, GLM, Kimi, Qwen, MiniMax, MiMo, Dots3, Inkling and others.
- **[KV Cache Hit Rate Simulator](/tools/kv-cache-hit-rate-simulator/)** — Calculate KV cache hit rate of preset or your own trace, under different memory budgets.

## Tech Stack

This site is built with:

- [Hugo](https://gohugo.io/) (v0.126.3) — static site generator
- [Hugo Blox](https://docs.hugoblox.com/) — theme and page builder (Tailwind CSS)
- [Pagefind](https://pagefind.app/) — static search (used in production builds on Netlify)

Content is written in Markdown with YAML front matter. Custom layouts and shortcodes live under `layouts/`.

## Precompressing static assets

The Netlify builds run `bash scripts/precompress.sh` after Hugo and, in production, Pagefind.
For a separate deployment, run the same command as the last build step before publishing.
It defaults to `public/` and accepts a different output directory as its first argument.

```sh
hugo --gc --minify
npx pagefind --site public
bash scripts/precompress.sh public
```

The script uses Bash, GNU utilities, gzip and the Brotli CLI (or Node.js when the CLI is unavailable).
It generates Brotli (quality 11) and gzip (level 6)
versions of text assets and WebAssembly. It keeps the originals and only writes
smaller variants. Use a clean build directory since the script manages the
`.br` and `.gz` files alongside eligible assets.

Deploy all three versions together. Configure the server to prefer Brotli when
accepted, fall back to gzip, and serve the original when neither is available.
Keep the original URLs and content types, set the matching `Content-Encoding` for
compressed responses, and include `Vary: Accept-Encoding` for caches.

### Self-hosted deployment

From the server checkout, run `git pull --ff-only && bash deploy.sh`. The server's
wrapper runs `scripts/deploy.sh` from the checkout when present. It also keeps a
copy of the two scripts outside the checkout so deployments work before merge.
The Linux deploy script needs Hugo, `flock`, and the compression tools above.

Each build runs in a fresh directory under `KVCACHE_RELEASES`. The script checks
the home page, blog, simulator and their compressed variants before atomically
switching `current`. It keeps `previous` for rollback. The `.well-known` and
`repo` directories remain in `KVCACHE_SHARED` and are linked into each build.
Set both paths to scratch directories when testing the deployment locally.

The HTTPS server serves `current` with `brotli_static on`, `gzip_static on` and
`gzip_vary on`. The one-time `legacy` snapshot preserves URLs missing from the
first clean build. Check the Brotli module's binary compatibility when upgrading
Nginx. Test `nginx -t` and verify the responses for `gzip, br`, `gzip` and
`identity` before and after reloading.

## Links

- Website: [https://kvcache.ai](https://kvcache.ai)
- GitHub Organization: [https://github.com/kvcache-ai](https://github.com/kvcache-ai)
- X (Twitter): [@KVCache_AI](https://x.com/KVCache_AI)
