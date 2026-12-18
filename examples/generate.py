# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Send a prompt to the selected Muse model and optionally ask a follow-up.

    muse-inference serve examples/generate.py -- "Name a lunar coffee shop." "Give it a tagline."

The launcher can reuse a running muse-inference server at the configured address.
With an explicit model path it starts a server for the duration of the script.
"""

import argparse

from muse_inference import Client


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("prompt", nargs="?", default="Name a coffee shop on the moon.")
    parser.add_argument("follow_up", nargs="?", help="A second prompt about the first reply")
    args = parser.parse_args()

    # Print time to first token (ms) and prefill and decode speeds (tokens/s) to stderr.
    g = Client(timings=True)
    system = "Be concise."
    answer = g.generate(args.prompt, system=system, temperature=0.7, max_tokens=2048)
    print(answer)

    if args.follow_up:
        g2 = Client()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": args.prompt},
            {"role": "assistant", "content": answer},
            {"role": "user", "content": args.follow_up},
        ]
        reply = g2.chat(messages)
        print(reply["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()
