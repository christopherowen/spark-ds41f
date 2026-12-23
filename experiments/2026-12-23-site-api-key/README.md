# API server without the SageMaker routes

**Status: not built, not run on a cluster.** Base: `0bba7108c86` (`exp/2026-12-22-candidate-88-performance`, image r8c).

The site setting `server.api_key` ([setup.md](../../docs/setup.md#api-key)) has the server ask for a key. vLLM checks the key on `/v1`, `/v2`, `/inference` and `/cohere`. Its Amazon SageMaker route, `/invocations`, runs the same generation outside those paths, so it answers without the key. This deployment has no use for it.

**One variable:** vLLM patch [0053](vllm/0053-Do-not-serve-the-SageMaker-routes.patch). The API server no longer registers `/invocations` and `/ping`, and no longer loads `model_hosting_container_standards`, whose bootstrap would register them again. It deletes eight lines and adds none. The setting itself is host code and needs no new image.

- `/ping` answered like `/health`, which stays. Nothing in this repository calls it; a load balancer that does should call `/health`.
- That library also set the root logger's level when it loaded. Without it, warnings of other Python packages may show up in the server's log.
- `/generative_scoring` still runs the model without the key.
- vLLM's own tests in `tests/entrypoints/serve/sagemaker` cover the removed routes. The release gate does not include them.

## Checks

- The patch applies to the pinned `app.py` and `routers.py`. No earlier patch of the series touches either file.
- vLLM's two files, before and after the patch, over stand-in modules: the patched server makes the same 11 startup calls in the same order, without the two SageMaker ones, and never imports the SageMaker module.
- `packages/spark_ds41/tests/entrypoints/serve/test_sagemaker_routes.py` builds the real app in a process of its own. It needs the image and has not run yet.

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
| `POST /invocations`, with or without the key | 404 |
| `GET /health` without the key | 200 |

No speed change is expected: no request path that remains is touched.
