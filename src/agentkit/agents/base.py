"""Base class for agents: a role, a prompt file, typed input and output, and tracing."""

from __future__ import annotations

import logging
import time
from abc import ABC
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar, cast

from pydantic import BaseModel

from agentkit.llm.base import LLMProvider
from agentkit.llm.router import ModelRouter
from agentkit.llm.types import Message
from agentkit.prompts import load_prompt

logger = logging.getLogger(__name__)

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)

_REQUIRED = ("name", "role", "prompt_file", "input_schema", "output_schema")


class BaseAgent(ABC, Generic[InputT, OutputT]):
    """One LLM-backed step, served by whichever model the router assigns to `role`.

    Subclasses set the class attributes. By default an agent makes one structured
    call: the prompt file as the system message, `render_input()` as the user
    message, and `output_schema` enforced. Override `_run` for anything else
    (tool loops, several calls). Agents never pick a model: they ask the router
    for their `role`, which the app declares.

    Prompts come from the app: set `prompts_package` (e.g. "myapp.prompts") on a
    shared app base class, or pass `prompts_dir` to the constructor.
    """

    name: ClassVar[str]
    role: ClassVar[str]
    prompt_file: ClassVar[str]
    input_schema: ClassVar[type[BaseModel]]
    output_schema: ClassVar[type[BaseModel]]
    prompts_package: ClassVar[str | None] = None

    def __init__(self, router: ModelRouter, *, prompts_dir: Path | None = None) -> None:
        missing = [attr for attr in _REQUIRED if not hasattr(self, attr)]
        if missing:
            raise TypeError(f"{type(self).__name__} must define: {', '.join(missing)}")
        if prompts_dir is None and self.prompts_package is None:
            raise TypeError(
                f"{type(self).__name__} needs a prompt source: set `prompts_package` "
                "or pass `prompts_dir`"
            )
        self.router = router
        self._prompts_dir = prompts_dir

    @property
    def llm(self) -> LLMProvider:
        """The provider routed to this agent's role."""
        return self.router.for_role(self.role)

    @cached_property
    def system_prompt(self) -> str:
        """The agent's instructions, read once from its prompt file."""
        if self._prompts_dir is not None:
            return load_prompt(self.prompt_file, directory=self._prompts_dir)
        return load_prompt(self.prompt_file, package=self.prompts_package)

    def run(self, data: InputT | dict[str, Any]) -> OutputT:
        """Validate input, run the agent inside an `agent` trace span, validate output."""
        validated = cast(InputT, self.input_schema.model_validate(data))
        spec = self.router.resolve(self.role)
        started = time.perf_counter()
        with self.router.tracer.observe(
            f"agent.{self.name}",
            as_type="agent",
            input=validated.model_dump(mode="json"),
            metadata={
                "role": self.role,
                "provider": spec.provider,
                "model": spec.model,
                "prompt": self.prompt_file,
            },
        ) as obs:
            output = cast(OutputT, self.output_schema.model_validate(self._run(validated)))
            obs.update(output=output.model_dump(mode="json"))
        logger.info(
            "agent finished",
            extra={
                "agent": self.name,
                "role": self.role,
                "duration_s": round(time.perf_counter() - started, 3),
            },
        )
        return output

    def render_input(self, data: InputT) -> str:
        """The user message for `data`. Defaults to indented JSON."""
        return data.model_dump_json(indent=2)

    def _run(self, data: InputT) -> OutputT:
        messages = [Message.system(self.system_prompt), Message.user(self.render_input(data))]
        return cast(
            OutputT,
            self.llm.structured(messages, self.output_schema, trace_name=f"{self.name}.llm"),
        )
