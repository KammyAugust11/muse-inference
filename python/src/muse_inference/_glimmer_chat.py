# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Serving adapters for a user-selected HF tokenizer or a Glimmer 1.5 release profile."""

from ._vendor.glimmer.chat_template import MuseGlimmerChatTemplate
from ._vendor.glimmer.serve import MuseGlimmerServingChat
from ._vendor.llm_server.errors import APIError


class SelectedTemplate(MuseGlimmerChatTemplate):
    def __init__(self, tokenizer_dir, **kwargs):
        # Explicit None selects the tokenizer's Jinja instead of the legacy default.
        kwargs.setdefault("chat_template", None)
        super().__init__(tokenizer_dir, **kwargs)


class SelectedTemplateChat(MuseGlimmerServingChat):
    def _normalize_reasoning(self, req):
        reasoning = req.reasoning or {}
        self._validate_reasoning_options(reasoning)
        kwargs = dict(req.chat_template_kwargs or {})
        # Accept OpenAI, OpenRouter, and direct template kwargs without allowing
        # one control to silently override another. No override: keep Jinja's default.
        controls = [v for v in (req.reasoning_effort, reasoning.get("effort"),
                                kwargs.get("reasoning_effort"), kwargs.get("reasoning_strength")) if v is not None]
        if controls:
            effort = controls[0]
            if any(value != effort for value in controls[1:]):
                raise APIError(400, "Conflicting reasoning effort controls", "invalid_request_error", "invalid_value")
            if effort not in ("low", "medium", "high", "xhigh"):
                raise APIError(400, "Expected reasoning effort low, medium, high or xhigh",
                               "invalid_request_error", "invalid_value")
            kwargs["reasoning_effort"] = effort  # Glimmer 1.5
            kwargs["reasoning_strength"] = effort  # external templates using the older keyword
        return req.model_copy(update={"reasoning": None, "reasoning_effort": None, "chat_template_kwargs": kwargs})
