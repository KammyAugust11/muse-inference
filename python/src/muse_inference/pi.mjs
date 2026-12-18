// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: Apache-2.0

// Activate only for muse-inference launches and their child Pi processes.
export default function (pi) {
  const configuration = process.env.MUSE_INFERENCE_PI_MODEL;
  if (!configuration) return;
  const { baseUrl, id, contextWindow, maxTokens, reasoningEfforts, input } = JSON.parse(configuration);
  const reasoning = reasoningEfforts.length > 0;
  pi.registerProvider("muse-inference", {
    baseUrl,
    api: "openai-completions",
    apiKey: "muse-inference",
    models: [{
      id,
      name: id,
      reasoning,
      thinkingLevelMap: Object.fromEntries(
        ["off", "minimal", "low", "medium", "high", "xhigh", "max"]
          .map(level => [level, reasoningEfforts.includes(level) ? level : null]),
      ),
      input,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow,
      maxTokens,
      compat: {
        supportsStore: false,
        // Glimmer's chat template accepts the system role.
        supportsDeveloperRole: false,
        supportsReasoningEffort: reasoning,
        supportsLongCacheRetention: false,
        maxTokensField: "max_tokens",
        sendSessionAffinityHeaders: true,
        sessionAffinityFormat: "openai",
      },
    }],
  });
}
