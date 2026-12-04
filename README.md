# mg-agentkit

Shared building blocks for LLM agent apps: role-routed OpenAI and Anthropic providers with image
inputs, a vetted model catalog with a deprecation guard, a budget cap, an image generation and
editing client, optional Langfuse tracing, JSON logging, and base classes for agents and tools.

The distribution is `mg-agentkit`; the import package is `agentkit`.

```
agentkit.config         Settings, model and image-model catalogs, deprecation guard, profile loading
agentkit.observability  Langfuse wrapper (tagged per app), JSON logging
agentkit.llm            Provider interface, OpenAI + Anthropic providers, ModelRouter, usage/cost,
                        image inputs, BudgetCap, ImageClient (generate/edit)
agentkit.tools          BaseTool (typed args, retries, optional cache, tracing)
agentkit.agents         BaseAgent (role-routed model, prompt file, typed I/O, tracing)
```

Imports only flow downward through those layers, and the library never imports app code.
`tests/test_architecture.py` enforces both rules.

## What the library owns, and what your app owns

| The library ships | Each app ships |
|---|---|
| `model_catalog.yaml`: what each model accepts (reasoning efforts, temperature rules) and costs | Its **roles**: the list of names its agents ask the router for |
| `deprecated_models.yaml`: models the provider has deprecated, with shutdown dates and replacements | Its **routing profiles**: YAML files mapping each role to a provider and model |
| `image_models.yaml`: image generation models, request defaults, prices, and budget reserves | Optionally its own image model file, and its spending cap |
| Validation: every resolved role is checked against both files | Its prompts, agents, tools, and a `Settings` subclass for its own fields |

No role names and no routing profile live in the library. Agents never pick a model; they ask
the router for their role, and the app's profile decides which model serves it.

## Install

Python 3.11+. Not on PyPI; apps depend on a pinned git tag:

```toml
# your app's pyproject.toml
dependencies = [
    "mg-agentkit @ git+https://github.com/maheshgadi-ai/mg-agentkit@v0.3.1",
]
```

To develop an app against a local checkout instead, see
[Local development vs. publishing](#local-development-vs-publishing).

## Defining roles and profiles in your app

### 1. Declare your roles

Roles are plain strings. Keep them in one place in your app:

```python
# myapp/config/__init__.py
from pathlib import Path

ROLES = ("writer", "critic", "summarizer", "judge")
DEFAULT_PROFILE = Path(__file__).parent / "models.yaml"
```

### 2. Write a routing profile

```yaml
# myapp/config/models.yaml
default:                       # required: fallback for any declared role not listed below
  provider: openai             # openai | anthropic
  model: gpt-6.2-sol
  max_tokens: 16000            # params a role doesn't set are inherited from here

roles:
  writer:
    provider: anthropic
    model: claude-opus-5-5
    reasoning_effort: medium
  critic:                      # a different provider than the writer: different blind spots
    provider: openai
    model: gpt-6.2-sol
    reasoning_effort: high
  summarizer:
    provider: openai
    model: gpt-6-luna
    reasoning_effort: low
  # judge is declared but not listed, so it uses `default`
```

Each entry takes `provider`, `model`, and optionally `temperature`, `max_tokens`, and
`reasoning_effort`. Unknown keys are rejected, so a typo like `temprature` fails at load time.

You can ship several profiles (say `models.yaml` and `models.budget.yaml`) and switch with
`MODELS_CONFIG_PATH`. A profile may also add or override catalog entries for models the library
doesn't list:

```yaml
capabilities:
  my-fine-tune: {provider: openai, efforts: [none, low, medium]}
pricing:
  my-fine-tune: {input_per_mtok: 3.0, output_per_mtok: 12.0}
```

### 3. Build the router

```python
from agentkit.config import Settings
from agentkit.llm import ModelRouter
from agentkit.observability import build_tracer, configure_logging

settings = Settings()
configure_logging("myapp", settings.log_level)
tracer = build_tracer(settings, app_name="myapp")
router = ModelRouter.from_settings(
    settings,
    default_profile=DEFAULT_PROFILE,
    roles=ROLES,
    tracer=tracer,
    max_cost_usd=5.0,  # optional hard cap on the run's spending
)

critic = router.for_role("critic")  # an LLMProvider bound to the critic's model
```

`roles=` is required. The router raises `ConfigurationError` when:

- code asks for a role that isn't declared (`router.for_role("crtic")`);
- the profile defines a role that isn't declared;
- a `MODEL__<ROLE>` environment override names a role that isn't declared.

A declared role the profile doesn't list falls back to `default`. (The lower-level
`ModelRouter(settings, models)` constructor still accepts `roles=None`, which turns these checks
off. Only use it for one-off scripts and tests.)

Every role is also validated after overrides are applied. Loading fails if a role uses a
deprecated model, a `reasoning_effort` the model doesn't accept, a `temperature` the model rejects
at that effort, or a model served by a different provider than the one named.

### 4. Override at runtime

Precedence, highest first:

1. `MODEL__<ROLE>=provider:model-id` replaces one role's provider and model, and keeps its params.
   Example: `MODEL__CRITIC=anthropic:claude-opus-5-5`.
2. The role's entry in the profile.
3. The `default` entry, after `MODEL__DEFAULT=provider:model-id`, or `LLM_PROVIDER` plus
   `OPENAI_MODEL` / `ANTHROPIC_MODEL`.

`MODELS_CONFIG_PATH=path/to/profile.yaml` swaps in a whole different profile.

### 5. Guard against deprecations in your tests

`load_models_config` rejects any role routed to a deprecated model. To also catch deprecated IDs
in a profile's `capabilities`/`pricing` overrides, add one test to your app:

```python
from agentkit.config import deprecated_references
from myapp.config import DEFAULT_PROFILE


def test_profile_uses_no_deprecated_model():
    assert deprecated_references(DEFAULT_PROFILE) == {}
```

Rules specific to your app (for example "the critic must use a different provider than the
writer") belong in your app's tests: load the profile with `load_models_config(path, roles=ROLES)`
and assert on `config.resolve(role, Settings())`.

## Settings

Subclass `Settings` to add your app's fields; the shared ones stay available and are read from
the environment and a `.env` file in the working directory.

```python
from agentkit.config import Settings as BaseSettings


class Settings(BaseSettings):
    database_url: str = "data/app.db"
```

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | unset | Only the providers a profile actually routes to need a key |
| `MODELS_CONFIG_PATH` | app's default profile | Use a different routing profile |
| `MODEL__<ROLE>` | unset | Override one role: `provider:model-id` |
| `LLM_PROVIDER`, `OPENAI_MODEL`, `ANTHROPIC_MODEL` | unset | Override the `default` entry |
| `IMAGE_MODEL` | `image_models.yaml`'s `default_model` | Image model for `router.image_client()` |
| `LLM_TIMEOUT_SECONDS` | `60` | Per-request SDK timeout |
| `LLM_MAX_RETRIES` | `3` | SDK retries |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | unset | Tracing is on only when both are set |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` | Self-hosted Langfuse URL |
| `LOG_LEVEL` | `INFO` | Pass to `configure_logging` |

The library never ships a `.env`; each app keeps its own `.env.example`.

## Structured output

`structured(messages, Schema)` returns a validated `Schema` instance. When you also need what
that one call used and cost (to log it per request, or bill it to a user), call
`structured_with_usage()` instead. It takes the same arguments and raises the same errors.

```python
from agentkit.llm import Message

result = router.for_role("critic").structured_with_usage([Message.user(draft)], Critique)
result.output  # the validated Critique
result.usage  # Usage for this call: input, output, reasoning, and cache tokens
result.cost_usd  # this call's cost; 0.0 if the model has no configured price
result.model  # the model ID the provider reported

critique, usage, cost_usd, model = result  # also unpacks
```

The usage and cost come from that call's own response, so they stay correct when several
threads call the same role at once. The call is still added to `router.usage` and the budget cap
as usual.

## Images in messages (vision)

Any user message can carry images. They are sent inline as base64 to either provider: an
`input_image` data URL for OpenAI, an `image` block (placed before the text) for Anthropic.

```python
from agentkit.llm import ImageInput, Message

photo = ImageInput.from_path("shelf.jpg")  # a local file
chart = ImageInput.from_bytes(png_bytes, detail="high")  # bytes you already have
reply = router.for_role("critic").complete(
    [Message.user("Which product is out of stock?", [photo, chart])]
)
```

- PNG, JPEG, GIF, and WebP are accepted; the format is detected from the bytes, so a wrong file
  extension doesn't matter, and anything else raises `ValueError`.
- `detail` (`auto`, `low`, `high`, `original`) is passed to OpenAI (default `auto`); Anthropic
  ignores it. Anthropic rejects an image over 10 MB base64-encoded, so the provider raises
  `LLMError` before sending one.
- Only user messages may carry images. `structured()` and agents work unchanged.
- Image tokens are part of each call's `input_tokens`, so their cost is in `router.usage` and the
  trace. The number of images is recorded too (`usage.input_images`, per role and per run).
  Traces get each image's type and size, never its data.

## Image generation and editing

`router.image_client()` returns an `ImageClient` for the OpenAI Images API. It shares the
router's budget cap, usage totals, and tracer.

```python
images = router.image_client()  # IMAGE_MODEL, else the file's default
logo = images.generate("A flat, minimal fox logo", size="1024x1024", quality="high")
Path("logo.png").write_bytes(logo.data)

mockup = images.edit(
    "Put this logo on a white ceramic mug, studio lighting",
    [logo.data, "mug_reference.jpg"],  # bytes, paths, or ImageInput
)
print(mockup.cost_usd, mockup.usage.output_tokens)
```

- `edit()` takes one or more reference images (PNG, JPEG, or WebP) and an optional `mask`
  (applied to the first image). Extra keyword arguments (`background=`, `output_compression=`,
  ...) go straight to the SDK.
- Each call returns `GeneratedImage(data, model, cost_usd, usage)`. Cost is computed from the
  usage OpenAI reports and the token prices in `image_models.yaml`. Image calls are totalled in
  `router.usage.images`, kept apart from `by_role`, and included in the run totals.
- The packaged `image_models.yaml` lists `gpt-image-2.6-flare` (default), `gpt-image-2.6-sunburst`,
  `gpt-image-2.5-flare`, and `gpt-image-2.5-sunburst`, with request defaults (`1024x1024`,
  `medium`, `png`). Deprecated image models (`gpt-image-2`, `gpt-image-1`, `dall-e-3`, ...) are
  refused.
- **Per-image reserve.** OpenAI publishes token prices for these models but no price per image,
  so the cost of a call isn't known until it returns. Each call holds `reserve_usd_per_image`
  (plus `reserve_usd_per_input_image` per reference image) against the budget cap until then. A
  model with no `pricing` entry is charged its full reserve, and so is a response that reports
  no usage.
- To use other models, defaults, or reserves, ship a file of the same shape and pass it:
  `router.image_client(config_path=MY_IMAGE_MODELS)`. `deprecated_references()` scans it too.

## Budget cap

`max_cost_usd=` (on `ModelRouter` or `from_settings`) puts every chat and image call made through
the router under one `BudgetCap`. Before each call it holds an upper estimate of that call's
cost; once the call returns, the real cost is recorded and the hold is released. A call that
could push spending past the cap raises `BudgetExceeded` (a subclass of `LLMError`) and is never
sent.

- Chat calls hold their input (estimated at 3 characters per token from the request's JSON,
  plus a fixed ceiling per image: 30,000 tokens on OpenAI, 4,784 on Anthropic) and `max_tokens`
  of output, at the model's catalog prices. A model with no price can't run under a cap.
- Image calls hold the per-image reserve described above. The reserve is an estimate, so a
  large or high-quality image can cost more than it holds; raise the reserve in your own image
  model file if that matters.
- Concurrent calls wait while other calls hold the money they need, and are refused only when
  nothing in flight could free enough room.
- `router.budget.charge(amount)` records other billed spending (a search API, say) against the
  same cap. `spent_usd` and `remaining_usd` report the state.

## Agents

```python
from typing import ClassVar
from pydantic import BaseModel
from agentkit.agents import BaseAgent


class Draft(BaseModel):
    text: str


class Critique(BaseModel):
    verdict: str
    feedback: str


class Critic(BaseAgent[Draft, Critique]):
    name: ClassVar[str] = "critic"
    role: ClassVar[str] = "critic"  # one of your declared roles
    prompt_file: ClassVar[str] = "critic"  # -> critic.md
    input_schema: ClassVar[type[BaseModel]] = Draft
    output_schema: ClassVar[type[BaseModel]] = Critique
    prompts_package: ClassVar[str | None] = "myapp.prompts"


critique = Critic(router).run({"text": "..."})
```

By default `run()` makes one structured call (system prompt from the file, input as JSON) and
returns a validated `output_schema` instance, inside an `agent.<name>` trace span. Override
`_run` for tool loops or multi-call agents. Set `prompts_package` once on a shared base class in
your app, or pass `prompts_dir=` to the constructor.

## Tools

```python
from pydantic import BaseModel
from agentkit.tools import BaseTool, ToolError, TransientToolError


class LookupArgs(BaseModel):
    key: str


class Lookup(BaseTool[LookupArgs]):
    name = "lookup"
    description = "Look up a value by key."
    args_schema = LookupArgs

    def _run(
        self, args: LookupArgs
    ) -> dict: ...  # raise TransientToolError to retry with backoff, ToolError to fail now
```

`tool.run(args)` validates arguments, retries transient failures with exponential backoff, and
returns a `ToolResult` (failures are data, so the model can see and react to them). Pass
`cache=ToolCache(dir, ttl_seconds=...)` to reuse successful results. Tools never call LLMs. To
offer a tool to a model, build `ToolSpec(name=t.name, description=t.description,
parameters=t.parameters_schema())`.

## Observability

- **Tracing.** `build_tracer(settings, app_name="myapp")` returns a Langfuse-backed tracer, or a
  no-op one when the keys are absent. Every trace is tagged `app:myapp` with `{"app": "myapp"}`
  metadata, so several apps can share one Langfuse project. Each LLM call records role, provider,
  model, token usage (cache reads and writes separately), and cost; agents and tools get their
  own spans. Langfuse failures are logged and never break the app.
- **Only the app's spans are exported.** The tracer passes `should_export_span=is_langfuse_span`
  to Langfuse. Without it, Langfuse also exports OpenTelemetry spans that provider SDKs and other
  LLM instrumentation emit in the same process, and each LLM call would be counted twice.
- **Usage.** `router.usage` holds run totals and a per-role breakdown of calls, tokens, cached
  tokens, input images, and USD cost (from catalog prices, with cache prices applied), plus
  `router.usage.images` for image generation.
- **Logging.** `configure_logging("myapp", level)` sends your app's loggers and `agentkit`'s
  through one JSON-lines handler (`json_output=False` for plain text). Until an app calls it, the
  library logs nothing.

## Testing your app

`agentkit.testing` provides test doubles, so agent and pipeline tests need no network access and no
API keys:

```python
from agentkit.config import Settings, load_models_config
from agentkit.llm import ModelRouter
from agentkit.observability import Tracer
from agentkit.testing import FakeLangfuse, anthropic_response, fake_anthropic_client

client = fake_anthropic_client(anthropic_response('{"verdict": "accept", "feedback": "ok"}'))
langfuse = FakeLangfuse()
router = ModelRouter(
    Settings(),
    load_models_config(DEFAULT_PROFILE, roles=ROLES),
    roles=ROLES,
    tracer=Tracer(langfuse),
    client_factory=lambda provider: client,
)

Critic(router).run({"text": "..."})
body = client.messages.create.calls[0]  # the exact request sent to the SDK
spans = langfuse.observations  # what would have gone to Langfuse
```

| Helper | What it is |
|---|---|
| `fake_openai_client(*responses)`, `fake_anthropic_client(*responses)` | Objects shaped like the SDK clients. Each call returns the next queued response, or raises it if it's an exception. Calls are recorded in `.responses.create.calls` / `.messages.create.calls`. An unexpected extra call fails the test. |
| `openai_response(...)`, `anthropic_response(...)` | Real, validated SDK response objects (text, tool calls, refusals, reasoning/thinking blocks, token usage), so the providers' parsing runs exactly as in production. |
| `fake_image_client(generate=(...), edit=(...))`, `image_response(...)` | An object shaped like the OpenAI client's `images` resource, recording `.images.generate.calls` / `.images.edit.calls`, and real `ImagesResponse` objects with a base64 image and usage. |
| `TINY_PNG` | A valid 1x1 PNG, for tests that need real image bytes. |
| `FakeLangfuse` | Records observations (`start_kwargs`, `updates`), scores, and `flush()`. |
| `RecordingCreate` | The queued-response callable the fake clients are built on. |

## Migrating an app

This section covers moving an app such as TabulynxAI or QuillvaneAI from its in-repo copies of these
modules to the library, and upgrading from 0.1.0.

### Local development vs. publishing

Keep the app's `pyproject.toml` pinned to a published tag at all times, so CI, Docker builds,
and anyone cloning the app get a reproducible install:

```toml
[project]
dependencies = [
    "mg-agentkit @ git+https://github.com/maheshgadi-ai/mg-agentkit@v0.3.1",
]

# Required when the app builds with hatchling: it rejects direct URL dependencies otherwise.
[tool.hatch.metadata]
allow-direct-references = true
```

**While developing both together**, install the app as usual, then replace the pinned copy with
an editable install of your checkout. Library edits then show up in the app without reinstalling:

```bash
cd ~/Desktop/myapp
uv pip install -e ".[dev]"            # installs the pinned tag
uv pip install -e ../mg-agentkit      # replaces it with your local checkout
python -c "import agentkit; print(agentkit.__file__)"   # should point into ../mg-agentkit/src
```

This lives only in your virtual environment. Nothing in the app's repo refers to the local
path, so it can't leak into a commit. Running `uv pip install -e ".[dev]"` again restores the
pinned tag.

**To publish a library change for apps to use:**

1. In mg-agentkit: bump `__version__` in `src/agentkit/__init__.py`, make sure CI passes, then
   tag and push: `git tag v0.3.1 && git push origin v0.3.1`.
2. In each app: change the pin to the new tag, reinstall with `uv pip install -e ".[dev]"`, and run
   the app's tests against the pinned version before committing.

Never pin an app to a branch name (`@main`): its installs would change without a commit.

### Moving from in-repo modules to the library

1. **Delete the copied modules** and import from `agentkit` instead:

   | Remove from the app | Import instead |
   |---|---|
   | `<app>/llm/` (all of it) | `agentkit.llm` |
   | `<app>/config/models.py`, `model_catalog.yaml`, `deprecated_models.yaml` | `agentkit.config` |
   | Shared fields in `<app>/config/settings.py` | Subclass `agentkit.config.Settings` (below) |
   | `<app>/observability/` | `agentkit.observability` |
   | `<app>/agents/base.py` | `agentkit.agents.BaseAgent` |
   | `<app>/tools/base.py`, `<app>/tools/cache.py` | `agentkit.tools` |
   | `tests/fakes.py` | `agentkit.testing` |

   Keep the app's routing profiles (`models.yaml`, `models.budget.yaml`), prompts, agents, tools,
   and any tool registry.

2. **Settings.** Make the app's `Settings` a subclass that declares only app fields. Keep a
   cached getter in the app, because the library has none:

   ```python
   from functools import lru_cache
   from agentkit.config import Settings as BaseSettings


   class Settings(BaseSettings):
       database_url: str = "data/chinook.sqlite"


   @lru_cache(maxsize=1)
   def get_settings() -> Settings:
       return Settings()
   ```

3. **Declare roles and wire the router.** Add `ROLES` and `DEFAULT_PROFILE` (see step 1 of
   [Defining roles and profiles](#defining-roles-and-profiles-in-your-app)), then update the calls
   whose signatures changed:

   | Before (in-repo) | After (agentkit 0.2.0) |
   |---|---|
   | `load_models_config()` | `load_models_config(DEFAULT_PROFILE, roles=ROLES)`: the path is required |
   | `ModelRouter.from_settings(settings, tracer=t)` | `ModelRouter.from_settings(settings, default_profile=DEFAULT_PROFILE, roles=ROLES, tracer=t)`: both required |
   | `build_tracer(settings)` | `build_tracer(settings, app_name="myapp")`: required, sets the `app:myapp` trace tag |
   | `configure_logging(level, json_output)` | `configure_logging("myapp", level, json_output=...)`: the app name comes first, and `json_output` is keyword-only |
   | `TRACE_TAGS` / `TRACE_METADATA` constants | `tracer.trace_attributes` |
   | `load_prompt(name)` (app's own loader) | Set `prompts_package = "myapp.prompts"` on a shared app agent base class |

4. **App-specific logging tweaks** move into the app. For example, TabulynxAI's sqlglot
   quieting now goes after `configure_logging`:
   `logging.getLogger("sqlglot").setLevel(logging.ERROR)`.

5. **Update tests:**
   - `from tests.fakes import ...` becomes `from agentkit.testing import ...`.
   - Assertions on an agent span's metadata gain `provider` and `model`. It is now
     `{"role", "provider", "model", "prompt"}`.
   - `BaseAgent.run()` now validates `_run`'s return value against `output_schema`.
   - Replace a test that scans the config directory for deprecated models with
     `deprecated_references(path) == {}` for each profile.
   - Keep the app's own role rules (e.g. "critic and writer use different providers") and its
     architecture test. Imports from `agentkit` are external to the app's layering.
   - Delete the app's tests for modules it no longer contains (`tests/llm/`, `tests/observability/`,
     and the generic parts of `tests/config/`). The library's suite covers them.

6. **Environment variables don't change.** `.env` files keep working as they are.

### Upgrading from 0.3.0

0.3.1 only adds `LLMProvider.structured_with_usage()` and `StructuredResult`. Nothing else
changes.

### Upgrading from 0.2.0

Nothing existing changes signature; 0.3.0 only adds. Things to know:

- **Catalog.** New models: `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `claude-fable-5-2`,
  `claude-haiku-5-5`. Every model now has cache read/write prices. The deprecation list adds the
  image models and Anthropic's retired models, and points OpenAI replacements at `gpt-6.2-sol`.
  Run your `deprecated_references()` test after upgrading.
- **Cost.** Cached prompt tokens are priced at their cache rate now, so reported costs drop for
  calls that hit a prompt cache. `Usage.input_tokens` is now the whole prompt on both providers;
  on Anthropic it used to exclude cache reads and writes.
- **Traces.** Langfuse `usage_details` now splits `input` (uncached) from `input_cache_read` and
  `input_cache_creation`, and SDK spans are no longer exported alongside the app's own.
- **Tests.** `pytest` now deselects tests marked `live`; run them with `pytest -m live`.

### Upgrading from 0.1.0

- `ModelRouter.from_settings` now requires `roles=`.
- The test doubles moved from the library's `tests/fakes.py` into the public `agentkit.testing`
  module. An unexpected extra call on a fake client now raises an `AssertionError` that names the
  call, not an `IndexError`.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

Tests never call real LLM or Langfuse APIs; they use the fakes in `agentkit.testing`. CI runs lint
and tests on Python 3.11 to 3.13, and builds the wheel to confirm the YAML data files ship with
it.

Live smoke tests (`tests/live/`) send a few small requests to the real APIs: vision on both
providers, then an image generation and an edit. They are deselected by default. Before a
release, run them with keys in the environment or a `.env` at the repo root (a test whose key is
missing is skipped; a $0.50 budget cap bounds the run):

```bash
pytest -m live
```

When a provider updates its model or deprecation pages, update `model_catalog.yaml`,
`image_models.yaml`, or `deprecated_models.yaml` (each records the date it was last checked),
then release a new version and note it in [CHANGELOG.md](CHANGELOG.md).

## License

MIT, copyright 2026 Venkata SatyaMahesh Gadi. See [LICENSE](LICENSE).

Author: Venkata SatyaMahesh Gadi ([GitHub: maheshgadi-ai](https://github.com/maheshgadi-ai)).
