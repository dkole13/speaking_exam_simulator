# Speaking Exam Simulator Architecture

## Project Structure

```text
speaking_exam_simulator/
├── .github/
│   └── workflows
│       └── main.yml                 # GitHub Actions workflow for automated checks.
├── models/                          # Directory for uploaded models.
│   └── .gitkeep
├── scripts/
│   ├── __init__.py                  # Scripts module initialization.
│   └── create_db.py                 # Creates and populates the SQLite database from the task corpus.
├── src/                             # Sources root.
│   ├── asr/                         
│   │   ├── __init__.py              # ASR module initialization.
│   │   ├── pauses.py                # Detection of pauses in user's speech.
│   │   ├── transcript.py            # Performs speech recognition and generate transcribes.
│   │   └── wer.py                   # Normalize transcribed text and counts Word Error Rate.
│   ├── db/
│   │   ├── __init__.py              # Database module initialization.
│   │   ├── audio_db.py              # Defines database operations and audio task data structures.
│   │   └── fetch_tasks.py           # Fetching tasks from the database and checking available task groups.
│   ├── core_utils/
│   │   ├── __init__.py              # Core utils module initialization.
│   │   ├── audio_utils.py           # Utils for playing, recording audio and checking available devices.
│   │   ├── constants.py             # Project-wide constants and default configuration values.
│   │   ├── logging_config.py        # Contains setup for logging.
│   │   └── timestamps.py            # Class Timestamps types for ASR model.
│   ├── llm/
│   │   ├── __init__.py              # LLM module initialization.
│   │   ├── config.py                # Loads and manages LLM configuration settings.
│   │   ├── exceptions.py            # Defines custom exceptions for LLM operations.
│   │   ├── generation.py            # Generates and validates LLM feedback for speaking tasks.
│   │   ├── model.py                 # Downloads, loads, and caches the local language model.
│   │   ├── prompt_templates.py      # Stores task-specific prompt templates.
│   │   ├── prompts.py               # Builds chat messages using the selected prompt template.
│   │   ├── schemas.py               # Defines Pydantic models for input data and feedback responses.
│   │   └── validators.py            # Extracts and validates structured JSON feedback.
│   └── start.py                     # Runs the speaking exam simulation workflow.
├── task_corpus/
│   ├── 0/                           # Audio recordings and transcripts for Listen and Repeat tasks.
│   └── 1/                           # Audio recordings and transcripts for Take an Interview tasks.
├── tests/
│   ├── test_asr.py                  # Tests ASR model initialization and transcription.
│   ├── test_create_db.py            # Tests database creation and corpus processing.
│   ├── test_generation.py           # Tests LLM feedback generation.
│   └── test_wer.py                  # Tests WER counting.
├── .env.example                     # Example of .env file for customizing LLM settings.
├── .gitignore                       # Specifies files and directories excluded from version control.
├── .pre-commit-config.yaml          # Configures pre-commit hooks for code quality checks.
├── .python-version                  # Specifies the Python version used by the project.
├── ARCHITECTURE.md                  # Describes the project architecture and module organization.
├── LICENSE.txt                      # Contains the GNU GPL v3.0 license.
├── Makefile                         # Configuration file for `make` command-line tool.
├── pyproject.toml                   # Project metadata, dependencies, and tool configuration.
├── README.md                        # Project overview, installation, usage, and documentation.
└── uv.lock                          # Locks exact dependency versions for reproducible environments.
```

---
