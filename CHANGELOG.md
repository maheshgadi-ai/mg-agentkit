# Changelog

All notable changes to mg-agentkit. Versions are git tags; apps pin one
(`mg-agentkit @ git+https://github.com/maheshgadi-ai/mg-agentkit@v0.3.1`).

## 0.3.1 (2026-12-04)

Additive only: nothing existing changes signature or behavior.

### Added

- **`LLMProvider.structured_with_usage(messages, schema, ...)`.** Same arguments and errors as
  `structured()`, but returns `StructuredResult(output, usage, cost_usd, model)`: the validated
  object plus that call's own `Usage` and cost in USD (0.0 when the model has no price). The
  usage and cost come from the call's own response, so they are correct under concurrent calls
  on a shared provider. The call is still recorded in `RunUsage` and the budget cap.
- `StructuredResult`, exported from `agentkit.llm`.

## 0.3.0 (2026-12-04)

Adds vision inputs, image generation, and a budget cap, so an app can use the library for
multimodal work. Nothing existing changes signature.

### Added

- **Image inputs.** `ImageInput.from_path()` / `from_bytes()` (PNG, JPEG, GIF, WebP, detected
  from the bytes) and `Message.user(text, images=[...])`. Images are sent as base64 to both
  providers: `input_image` data URLs on OpenAI, `image` blocks on Anthropic. Image counts are
  recorded in `RunUsage` (`input_images`, per role and per run) and in trace metadata. Traces get
  each image's type and size, never the data.
- **Image client.** `ImageClient.generate(prompt)` and `ImageClient.edit(prompt, images,
  mask=...)` on the OpenAI Images API, with reference images as `ImageInput`, bytes, or paths.
  Each call returns `GeneratedImage(data, model, cost_usd, usage)`, is traced, and is totalled
  in `RunUsage.images`. Get one with `router.image_client()`, which shares the router's budget,
  usage, and tracer.
- **`image_models.yaml`** with `gpt-image-2.6-flare` (default), `gpt-image-2.6-sunburst`,
  `gpt-image-2.5-flare`, and `gpt-image-2.5-sunburst`: request defaults, token prices, and a
  per-image budget reserve, since OpenAI publishes no price per image.
  `load_image_config(model, path=...)` loads it or an app's own file and refuses deprecated
  models. `IMAGE_MODEL` picks the default model.
- **Budget cap.** `BudgetCap` and `BudgetExceeded`. `ModelRouter(..., max_cost_usd=)` and
  `from_settings(..., max_cost_usd=)` hold each chat and image call's estimated cost before
  sending it and refuse any call that could pass the cap. Holds are thread-safe, and concurrent
  calls wait for room.
- **Prompt cache accounting.** `Usage.cache_read_tokens` / `cache_write_tokens`,
  `Pricing.cache_read_per_mtok` / `cache_write_per_mtok`, cache prices for every catalog model,
  and cache tokens in `RunUsage` and in Langfuse `usage_details`.
- **Models.** `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `claude-fable-5-2`, and
  `claude-haiku-5-5` in the catalog.
- **Test doubles.** `fake_image_client()`, `image_response()`, and `TINY_PNG` in
  `agentkit.testing`; `cached_tokens=` on `openai_response()`; `cache_read_tokens=` /
  `cache_write_tokens=` on `anthropic_response()`.
- **Live smoke tests** (`pytest -m live`, deselected by default): vision on both providers, and
  image generation and editing.
- `build_tracer(..., extra=)` passes more keyword arguments to `Langfuse(...)`.
- `BudgetCap.remaining_usd`; `referenced_models()` also reads image model files.

### Changed

- **Langfuse exports only the app's own spans** (`should_export_span=is_langfuse_span`).
  Langfuse's default filter also exported OpenTelemetry spans from provider SDKs and other
  LLM instrumentation in the same process, which counted LLM calls twice.
- **Cost of cached tokens.** Cache reads and writes are priced at their own rates instead of the
  full input price.
- `Usage.input_tokens` is now the whole prompt on Anthropic too (uncached + cache write + cache
  read), matching OpenAI.
- `ModelRouter.for_role()` is thread-safe: concurrent first calls create one provider.
- **Deprecations** checked 2026-12-04 against both providers' pages: added the OpenAI image
  models (`gpt-image-2` shuts down 2027-02-10; `gpt-image-1.5`, `gpt-image-1-mini`, and
  `chatgpt-image-latest` on 2026-12-01; `gpt-image-1` and `dall-e-*` already gone), the 2026
  search/computer-use/base-model shutdowns, and Anthropic's deprecated and retired models
  (including `claude-opus-4-5`, which retires 2027-01-22). Replacements for `gpt-5`, `gpt-5-pro`,
  `o3`, `o3-pro`, `gpt-5.1`, and `gpt-5.3-codex` now point at `gpt-6.2-sol`, as the OpenAI page
  does.
- Catalog prices re-checked 2026-12-04. Anthropic capabilities note that `temperature` was
  removed in API version 2026-10-21.

## 0.2.0 (2026-11-16)

- `ModelRouter.from_settings` requires `roles=`.
- Test doubles are public in `agentkit.testing`. A fake client that runs out of queued
  responses raises an `AssertionError` naming the call.

## 0.1.0 (2026-11-16)

- First release: settings, model catalog and deprecation guard, role-routed OpenAI and
  Anthropic providers, Langfuse tracing, JSON logging, `BaseTool`, `BaseAgent`, and prompts.
