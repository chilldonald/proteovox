<div align="center">
<pre align="left">
  /\  /\  /\      ____            _
  ||  ||  ||     |  _ \ _ __ ___ | |_ ___  _____   _____  __
  ||  ||  ||     | |_) | '__/ _ \| __/ _ \/ _ \ \ / / _ \ \/ /
  \___||___/     |  __/| | | (_) | ||  __/ (_) \ V / (_) >  <
      ||         |_|   |_|  \___/ \__\___|\___/ \_/ \___/_/\_\
      ||
      ||
      \/
</pre>

*Many minds. One voice.*

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-0.1.0-lightgrey?style=flat-square)](https://github.com/chilldonald/proteovox)
[![License](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)](LICENSE)

A terminal client for large language models.

[Installation](#installation) · [Usage](#usage) · [Architecture](#architecture)

</div>

---

## Overview

Proteovox is an interactive terminal client built around a unified LLM provider interface. It manages conversation context, generation parameters and token usage within a single terminal session.

The current implementation uses the Google Gemini Interactions API.

## Features

- Streaming and non-streaming generation
- Interactive model selection
- Configurable generation parameters
- Conversation context management
- Session token usage statistics
- Markdown rendering and syntax highlighting
- Error handling with exponential backoff

## Installation

Python 3.12 or later is required.

```bash
git clone https://github.com/chilldonald/proteovox.git
cd proteovox

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Create a local environment file:

```bash
cp .env.example .env
```

Add your Gemini API key to `.env`:

```env
GEMINI_API_KEY=your_api_key
```

API keys are available through [Google AI Studio](https://aistudio.google.com/apikey).

## Usage

```bash
python -m proteovox.main
```

Enter a prompt to start a conversation. Commands are prefixed with `/`.

### Commands

| Command | Description |
| :--- | :--- |
| `/help` | Show available commands |
| `/model` | List available models |
| `/model <name>` | Change the active model |
| `/config` | Show generation configuration |
| `/temperature <value>` | Set temperature |
| `/top_p <value>` | Set top-p |
| `/max_tokens <value>` | Set maximum output tokens |
| `/stream` | Toggle streaming |
| `/stats` | Show session statistics |
| `/reset` | Reset the current session |
| `/exit` | Exit Proteovox |

### Default configuration

| Parameter | Value |
| :--- | :--- |
| Model | `gemini-3.5-flash-lite` |
| Temperature | `0.7` |
| Top-p | `0.9` |
| Max output tokens | `1024` |
| Streaming | `True` |

Generation parameters can be changed during an active session.

## Architecture

```text
                ProteovoxCLI
                     |
                BaseProvider
                     |
               GeminiProvider
                     |
           Gemini Interactions API
```

The provider abstraction separates API-specific logic from the terminal interface. Additional providers can be implemented through the `BaseProvider` abstract class.

### Package structure

```text
proteovox/
├── proteovox/
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── gemini.py
│   ├── __init__.py
│   ├── config.py
│   └── main.py
├── .env.example
├── .gitignore
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

### Session management

Conversation context is maintained using `previous_interaction_id`. Token usage is accumulated throughout the session.

Changing the active model or executing `/reset` clears the local session state.

### Error handling

Non-streaming requests use exponential backoff for transient API errors, with a maximum of three attempts.

Streaming requests are not retried. Failed requests do not advance the conversation context.

## Dependencies

| Package | Version |
| :--- | :--- |
| `google-genai` | 3.10.0 |
| `python-dotenv` | 1.2.4 |
| `pydantic` | 2.14.4 |
| `rich` | 15.0.0 |

## Limitations

Google Gemini is currently the only implemented provider. Model availability depends on API access, and not every listed model supports the Interactions API.

## License

Distributed under the [MIT License](LICENSE).

---

<div align="center">
<sub>Proteovox · v0.1.0</sub>
</div>