// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: Apache-2.0

import { streamSimple } from "@oh-my-pi/pi-ai";

export default function (omp) {
  const configuration = process.env.MUSE_INFERENCE_OMP_MODEL;
  if (!configuration) return;
  const { baseUrl, id, contextWindow, maxTokens, reasoningEfforts, input } = JSON.parse(configuration);
  const reasoning = reasoningEfforts.length > 0;
  omp.registerProvider("muse-inference", {
    baseUrl,
    api: "muse-inference-openai",
    apiKey: "muse-inference",
    streamSimple(model, context, options) {
      // Side turns and subagents have their own provider IDs, unlike the UI session.
      const headers = { ...options?.headers };
      if (options?.sessionId) headers.session_id = options.sessionId;
      return streamSimple({ ...model, api: "openai-completions" }, context, { ...options, headers });
    },
    models: [{
      id,
      name: id,
      reasoning,
      thinking: reasoning ? {
        mode: "effort",
        efforts: reasoningEfforts,
        requiresEffort: true,
      } : undefined,
      input,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow,
      maxTokens,
      compat: {
        supportsStore: false,
        supportsDeveloperRole: false,
        supportsReasoningEffort: reasoning,
        supportsForcedToolChoice: false,
        maxTokensField: "max_tokens",
      },
    }],
  });
}
