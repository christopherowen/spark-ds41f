# API server without the routes we do not use

**Status: not built, not run on a cluster.** Base: `0bba7108c86` (`exp/2026-12-22-candidate-88-performance`, image r8c).

The site setting `server.api_key` ([setup.md](../../docs/setup.md#api-key)) has the server ask for a key. vLLM checks the key on `/v1`, `/v2`, `/inference` and `/cohere`. Three groups of its other routes do something a caller without the key should not be able to do, and this deployment has no use for them.

**One variable:** which routes the API server registers. Both patches only delete lines. The setting itself is host code and needs no new image.

| Patch | Route | What a caller without the key can do on r8c |
|---|---|---|
| [0053](vllm/0053-Do-not-serve-the-SageMaker-routes.patch) | `/invocations`, `/ping` (Amazon SageMaker) | Generate text, as on `/v1` |
| [0054](vllm/0054-Do-not-serve-generative-scoring-and-elastic-scaling.patch) | `/generative_scoring` | Run the model, to score given answers to a prompt |
| 0054 | `/scale_elastic_ep`, `/is_scaling_elastic_ep` | Reset the counters of `/metrics`. The engine itself refuses to resize |

The right-hand column is from reading vLLM's source, not from a running server.

- 0053 also stops loading `model_hosting_container_standards`, whose bootstrap would register the SageMaker routes again.
- `/ping` answered like `/health`, which stays. Nothing in this repository calls it; a load balancer that does should call `/health`.
- That library also set the root logger's level when it loaded. Without it, warnings of other Python packages may show up in the server's log.
- `/tokenize`, `/detokenize`, `/load`, `/metrics` and the health checks stay open. Sonar uses `/tokenize` and `/load`, and the lab reads `/metrics` to see that the server is idle.
- vLLM's own tests of the removed routes will fail. The release gate does not include them.

## Checks

- The patches apply to the three pinned files they change. No earlier patch of the series touches those files.
- vLLM's `app.py` and `routers.py`, before and after both patches, over stand-in modules: the patched server makes the same 14 other startup calls in the same order, and never imports the modules of the removed routes.
- `packages/spark_ds41/tests/entrypoints/serve/test_unserved_routes.py` builds the real app in a process of its own. It needs the image and has not run yet.

## To run

The lock leaves the patch head and tree empty until the series is replayed. On a build host, from the pushed commit:

```bash
bin/spark --cluster-config experiments/2026-12-23-site-api-key/tp4.json build prepare --lock
```

Then build, run the release tests, and boot once with a key in `config/site.json`:

| Request | Expected |
|---|---|
| `POST /v1/chat/completions` without the key | 401 |
| the same with the key | 200 |
| `POST` to `/invocations`, `/generative_scoring` or `/scale_elastic_ep`, with or without the key | 404 |
| `GET /health` without the key | 200 |

No speed change is expected: no request path that remains is touched.
