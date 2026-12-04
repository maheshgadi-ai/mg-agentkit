# Design decisions

Short records of choices made where requirements left room for interpretation.

## 2026-11-16: 0.1.0, extracted from TabulynxAI

**Source.** `llm/`, `config/` (settings, model catalog, deprecation list, profile loading), and
`observability/` come from TabulynxAI, which got them from QuillvaneAI. TabulynxAI has no
`BaseTool`, so `tools/base.py` and the `ToolCache` it uses come from QuillvaneAI. `BaseAgent`
merges both versions: TabulynxAI's API, plus QuillvaneAI's checks for required class attributes,
output validation, and provider/model in the agent span. All three are the author's projects.

**Roles and profiles belong to apps.** The library ships no `models.yaml` and no role names.
`load_models_config(path)` now requires a path, and `ModelRouter.from_settings` takes the app's
`default_profile`. `MODELS_CONFIG_PATH` still overrides it.

**Declared roles are opt-in.** With `roles=`, the loader and router reject undeclared role names
in the profile, in `MODEL__<ROLE>` overrides, and in `for_role()`. Without it, behavior matches
TabulynxAI: unknown roles fall back to `default`. Opt-in keeps migration a one-line change. Apps
should pass `roles=` anyway, because a typo'd role otherwise runs on the default model without
any error.

**The deprecation guard is a public helper.** TabulynxAI's test scanned its own config directory.
Apps can't reach into the library's tests, so the scan is now `deprecated_references(path)`, which
an app calls from its own test suite. The loader still rejects routed deprecated models on its own.

**App-specific rules stay in apps.** TabulynxAI's `test_profiles.py` rules (critic provider differs
from generator, budget-profile cost rules, tier/price dominance) are about its roles. They stay in
TabulynxAI. Generic profile behavior (catalog shadowing, adding model facts) moved to
`tests/config/test_models.py`.

**Settings is a base class.** Database, reflection, and schema fields were removed. Apps subclass
`Settings`. `get_settings()` was dropped because the cached instance must be of the app's subclass,
so each app keeps its own one-line cached getter.

**Tracing tag.** `build_tracer(settings, app_name=...)` requires the app name and tags every trace
`app:<name>`. A bare `Tracer(client)` with no `app_name` adds no trace attributes, which tests rely
on.

**Logging.** `configure_logging(app_name, ...)` configures the app's logger and `agentkit`'s with
one shared handler. TabulynxAI's `sqlglot` quieting was app-specific and was dropped. The package
adds a `NullHandler`, so it is silent until an app configures logging.

**Prompts.** `load_prompt(name, package=... | directory=...)` takes exactly one source.
`BaseAgent.prompts_package` (importlib.resources, works from an installed wheel) or the
`prompts_dir=` constructor argument supplies it.

**Not extracted.** QuillvaneAI's `ToolRegistry` (tied to its HTTP client), TabulynxAI's
connectors, SQL safety, orchestrator, evals, and CLI, and the live smoke tests (which exercise
app roles). The test fakes stayed in `tests/fakes.py` (made public in 0.2.0).

**Dependencies.** The same floors as TabulynxAI. Both provider SDKs and Langfuse are core
dependencies, not extras: every app so far uses all three, and the tracer works without Langfuse
keys anyway.

**Version** is single-sourced from `agentkit.__version__` through hatch's version hook.

## 2026-11-16: 0.2.0, review changes

**`roles=` is required in `ModelRouter.from_settings`.** It is the entry point apps use, so
undeclared-role protection is now always on there. The `ModelRouter(...)` constructor still
accepts `roles=None` for tests and one-off scripts that build a `ModelsConfig` inline. Requiring it
there too would force every low-level test to invent a role list.

**Test doubles are public in `agentkit.testing`.** Apps were keeping their own copies of
`tests/fakes.py`. The module imports only the SDKs' type packages (already core dependencies),
not pytest, so importing it costs apps nothing. It sits at the top of the layering, so no library
module can import it (enforced by the architecture test). Now that it's public, a fake client
that runs out of queued responses raises an `AssertionError` naming the call, not a bare
`IndexError`.

**Tool cache checked against QuillvaneAI's latest.** `tools/base.py` and `tools/cache.py` (last
changed 2026-11-15) match QuillvaneAI's current code apart from docstrings. Both fixes are
present: results with empty data (`[]`, `{}`, `""`, `None`) are never written, and the key covers
`{"args": <validated args>, "v": cache_version}`. Tests were added for each. They fail when the
fix is removed (checked by reverting each fix temporarily).

**Dependency pinning for apps.** Apps pin a git tag in `pyproject.toml` and override it locally with
an editable install in the virtual environment. The local path never appears in a tracked file.
`[tool.uv.sources]` was considered and rejected, because pip and CI ignore it. Tested with a
throwaway app: pinned install, editable override, and restoring the pin all work, and hatchling
rejects the git dependency without `allow-direct-references`.

## 2026-12-04: 0.3.0, vision, image generation, and a budget cap

**Source.** The model catalog, deprecation list, budget cap, cache-token accounting, Langfuse span
filter, and image generation code come from AdlantisAI (the author's project), the newest version
of these modules. Its catalog was then re-checked against the providers' pages on 2026-12-04.
That check changed the OpenAI replacements to `gpt-6.2-sol` and `gpt-image-1`'s replacement to
`gpt-image-2.5-flare`, added `claude-opus-4-5` and older Claude retirements, and added
`claude-fable-5-2` and `claude-haiku-5-5`.

**Kept app-agnostic.** AdlantisAI's image config maps its own output channels to sizes, and its
router enforces its role rules and named profiles. None of that came over. `image_models.yaml`
has request defaults per model, and every call can override them. AdlantisAI's generator only
generated; `ImageClient` also edits with reference images and an optional mask.

**Older catalog entries kept.** AdlantisAI dropped `gpt-6-astra`, `gpt-6-sol`, and
`gpt-5.6-terra` from its catalog. They are still served, priced, and not deprecated, and apps
built on 0.2.0 may route to them, so they stay. Their cache prices were added from the same
pricing page.

**Image inputs are new code.** AdlantisAI had none. `ImageInput` holds base64 so that `Message`
stays JSON-serializable and can be replayed. The format is detected from magic bytes rather than
the file extension. Only user messages may carry images, because neither provider accepts them
in assistant turns, and tool-result images aren't needed yet.

**Budget holds for images.** The text estimate (request JSON at 3 chars/token) would count an
image's base64 size, which says little about its tokens and would make a 2 MB photo look like
900K tokens. Each image is held at a fixed per-provider ceiling instead: 4,784 tokens on Anthropic
(the documented visual-token cap) and 30,000 on OpenAI (the documented per-image patch cap).
Image generation holds a configured per-image reserve, because OpenAI publishes token prices but
no per-image price for its image models. It is an estimate, not a bound, and the docs say so.

**Image generation totals are separate from roles.** `RunUsage.images` keeps image calls out of
`by_role`. Recording them under a made-up role name would give the library a role of its own.
They still count in the run totals, so the budget sees them without a separate `charge()`.

**Not ported.** AdlantisAI's Anthropic prompt caching (`cache_control` breakpoints) changes
request bodies and is a separate decision. Its accounting is in, so cached tokens are priced
correctly whenever an app or provider caches. Long-context prices (OpenAI above 272K tokens,
Claude Haiku 5.5 above 100K) are still not modeled.

**Live tests.** `tests/live/` is marked `live` and deselected by default (`addopts` has
`-m 'not live'`), and `pytest -m live` runs it. The root conftest strips API keys for every test,
so the live conftest captures them at import and restores them only for live tests. It also
reads a `.env` at the repo root.

## 2026-12-04: 0.3.1, usage and cost from `structured()`

**A separate method, not a flag.** `structured_with_usage()` was chosen over
`structured(..., with_usage=True)`. With a flag, the return type depends on an argument value,
which needs `@overload`s with `Literal[True]`/`Literal[False]` to type correctly, and a reader
can't tell what a call returns without checking its arguments. A second method keeps
`structured()`'s signature and return type exactly as they were, which keeps the release
additive. `structured()` now calls the new method and returns `.output`.

**A named tuple, not a bare pair.** `StructuredResult(output, usage, cost_usd, model)` is a
generic `NamedTuple`, like `GeneratedImage(data, model, cost_usd, usage)`. It reads by name and
still unpacks. A `(result, usage)` pair would have left the cost to be recomputed by the caller,
who doesn't have the provider's pricing to hand.

**Cost comes from the response.** Reading `provider.usage` before and after a call (the diff)
mixes in other threads' calls when a provider or router is shared. The method instead prices
the call's own `response.usage` with `cost_of(..., self.pricing)`. That is the same calculation
`_record` uses for `RunUsage` and the trace, so the three agree.

**Still goes through `complete()`.** An earlier draft added a private path from `complete()` that
also returned the cost. That would have bypassed any app subclass that overrides `complete()`,
which is a behavior change, so the method calls `complete()` exactly as `structured()` did.

**Failed calls.** When the output is missing or invalid, the method raises
`StructuredOutputError` as before and returns no usage. The call is still counted in
`RunUsage` and the trace. Attaching usage to the exception was left for later.
