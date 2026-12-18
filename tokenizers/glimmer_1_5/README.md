# Muse Glimmer 1.5 tokenizer resources

`chat_template.jinja` is the Glimmer 1.5 serving template (SHA-256
`ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`).
It accepts `low`, `medium`, `high`, and `xhigh` reasoning effort; the default
is `xhigh`. It lists the tool recipients in `# Valid recipients:` sorted by
code point. Use this template with 1.5, not with Glimmer 1.0.

`tokenizer.json` is an unchanged copy of the
[1.0 resource](../glimmer_1_0/README.md), and `tokenizer_config.json` differs
from it only in `model_max_length`, 1,048,576 for Glimmer 1.5's context. The
o200k pre-tokenizer, vocabulary, special token IDs, and response parser are
shared.

These are tokenizer resources, not model weights or a downloadable checkpoint.
The template can render a JSON-schema prompt hint. The current HTTP server does
not implement constrained JSON decoding and rejects `response_format.type=json_schema`.
