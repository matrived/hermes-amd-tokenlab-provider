# AMD Token Lab for Hermes Agent

A model-provider plugin that adds [AMD Token Lab](https://notebooks.amd.com/tokenlab) to
[Hermes Agent](https://github.com/NousResearch/hermes-agent).

Token Lab is AMD's inference service for members of the AMD AI Developer Program. It serves open
models on AMD Instinct GPUs behind an OpenAI-compatible Chat Completions API at
`https://api.tokenlab.amd.com/v1`. The plugin registers the provider `amd-tokenlab` (alias
`amd-token-lab`) in the `hermes model` picker, and Hermes's built-in OpenAI-compatible client does
the rest: streaming, tool calls and the live model list. Context and output limits come from
[models.dev](https://models.dev), which lists the provider as `amd-tokenlab`.

## Requirements

- Hermes Agent 0.23.6 or later
- A Token Lab API key

## Get a key

Join the AMD AI Developer Program and create a key at
[notebooks.amd.com/tokenlab](https://notebooks.amd.com/tokenlab). The same page has the Token Lab
documentation, the model list and your usage. Token Lab is a free beta; each key has a rate limit
and a usage-point allowance, see [notebooks.amd.com/tokenlab](https://notebooks.amd.com/tokenlab).

## Install

From the Hermes plugin catalog:

```sh
hermes plugins install amd-tokenlab-provider
```

Or straight from this repository:

```sh
hermes plugins install https://github.com/matrived/hermes-amd-tokenlab-provider
```

The install asks for `AMD_TOKENLAB_API_KEY`. You can also set it later, either by picking
**AMD Token Lab** in `hermes model` and pasting the key, or by adding it to `~/.hermes/.env` (or
your shell environment):

```sh
AMD_TOKENLAB_API_KEY=your_key_here
```

Then choose a model:

```sh
hermes model                     # pick "AMD Token Lab", then a model
hermes chat --provider amd-tokenlab --model DeepSeek-V4.1-Flash
```

To use a different endpoint (a proxy in front of Token Lab, for example), set
`AMD_TOKENLAB_BASE_URL`. The default is `https://api.tokenlab.amd.com/v1`.

To remove the plugin: `hermes plugins remove amd-tokenlab-provider`.

## Models

The picker shows the live list from `/v1/models`, with these models first. The first one is the
default. Context windows and image input are as models.dev lists them.

| Model | Context | Images | Notes |
|---|---|---|---|
| `DeepSeek-V4.1-Flash` | 1M | yes | Default |
| `DeepSeek-V4-Flash` | 1M | no | |
| `Qwen3.8-27B` | 256K | yes | Fewer reasoning levels (see below) |
| `Qwen4-35B-A3B` | 1M | yes | |
| `Gemma-4-31B-IT` | 256K | yes | Used for auxiliary tasks (compression, summaries, vision) |
| `MiniCPM-V-4.7-35B-A3B` | 256K | yes | |
| `MiniCPM5-2B` | 128K | no | Small and fast |

`MiniCPM-V-4.7-1B` is served too and appears in the live list, but it is left out of the curated
list because its tool calling is not reliable enough for agent use. The routing endpoints `Clef`,
`d3` and `d3-flash` that `/v1/models` also lists are not chat models, so the picker hides them.

## Reasoning effort

Token Lab takes a top-level `reasoning_effort`, and the levels it accepts depend on the model. The
plugin sends only levels the model accepts. A level the model does not have is lowered to the
nearest weaker one it does have, never raised.

| Model | Accepted levels | What Hermes sends |
|---|---|---|
| DeepSeek-V4.1-Flash, DeepSeek-V4-Flash | none, minimal, low, medium, high, xhigh, max | The level you pick (`ultra` becomes `max`) |
| Qwen4-35B-A3B | none, low, high, xhigh | `minimal` and `medium` become `low`, `max` and `ultra` become `xhigh` |
| Qwen3.8-27B | none, low, medium, xhigh | `minimal` becomes `low`, `high` becomes `medium`, `max` and `ultra` become `xhigh` |
| Gemma 4, MiniCPM | not confirmed | No effort field; the server default applies |

- Thinking off (`/reasoning none`) sends `reasoning_effort: none`.
- With no effort set, nothing is sent and the server default applies. At the time of writing that
  means DeepSeek V4 answers without reasoning and Qwen3.8 reasons at `xhigh`.
- The effort step in `hermes model` offers only the levels above, and skips models whose levels
  are not confirmed.

Without the clamp, `high` on Qwen3.8 fails with HTTP 400: "Unexpected reasoning effort high.
Supported types are xhigh (default), medium, and low."

## What this plugin does and sends

- It registers one model provider (`amd-tokenlab`). It adds no tools, hooks, middleware, slash
  commands, background processes or telemetry. It reads and writes no files, runs no shell
  commands, and makes no network requests of its own.
- When you use the provider, Hermes's own OpenAI-compatible client sends your prompts, the
  conversation history, tool definitions and tool results, any images you attach, and your
  `AMD_TOKENLAB_API_KEY` (as a Bearer token) to `https://api.tokenlab.amd.com/v1`
  (`/chat/completions`), and the key to `/v1/models` to list models. If you set
  `AMD_TOKENLAB_BASE_URL`, those requests go to that URL instead.
- Hermes stores the key where it stores other provider keys (`~/.hermes/.env` or its credential
  pool). The plugin never reads it directly.
- What AMD does with requests is covered by the Token Lab terms on
  [notebooks.amd.com/tokenlab](https://notebooks.amd.com/tokenlab).

## Development

The tests load the plugin the way an installed copy loads: they copy it into a throwaway
`HERMES_HOME` and let Hermes discover it. They need a Python environment with Hermes Agent's
dependencies and pytest, and a Hermes Agent checkout to import from
([`.github/workflows/tests.yml`](.github/workflows/tests.yml) sets one up):

```sh
HERMES_AGENT_REPO=/path/to/hermes-agent PYTHONPATH=/path/to/hermes-agent python -m pytest -q
hermes plugins validate /path/to/hermes-amd-tokenlab-provider --install-deps
```

The plugin has no Python dependencies beyond Hermes itself.

## License

MIT. See [LICENSE](LICENSE).
