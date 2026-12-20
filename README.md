# Speaking Exam Simulator

The project is aimed at helping the user prepare for the speaking section of international 
language exams (specifically TOEFL iBT as of 2026). It includes a database of tasks of all types
(Listen and Repeat, Take an Interview), does ASR and then provides LLM-based feedback. This project doesn't require GPU.

## Tech Stack

- **Runtime**: Python 3.13.
- **Package Manager**: uv.
- **ASR**: NVIDIA NeMo + Parakeet TDT 0.6B (Automatic Speech Recognition).
- **LLM**: llama-cpp-python + LiquidAI LFM2.5-1.2B-Instruct (Local LLM Inference, available for CPU).
- **Data Validation**: Pydantic.
- **Database**: SQLite.

## Quick Start

### Prerequisites

- **Python**: 3.13 or later.
- **uv**: Python package and project dependency manager.
- **Git**: For cloning the repository.
- **CMake**: Optional; Required if llama-cpp-python needs to be built from source.
- **C++ Compiler**: Optional; Required for building llama-cpp-python from source.
- **Internet Connection**: Required for downloading pretrained models from Hugging Face.
- **GPU**: Optional; the project supports CPU-only inference.

### 1. Installation

1. Clone the repository:
```bash
git clone https://github.com/dkole13/speaking_exam_simulator
```

2. Install `uv` (only required if `uv` is not installed globally):
```bash
pip install uv
```

3. Environment setup:
```bash
uv init venv
```

4. Install dependencies via `uv`:
```bash
uv sync
```

5. Install `pre-commit` hooks:

```bash
uv run pre-commit install
```

Alternatively, for 4 and 5 steps you can run `make init` provided in the `Makefile`.

### 2. Configure models

The project uses the following models:

- **ASR:** `nvidia/parakeet-tdt-0.6b-v2`
- **LLM:** `LiquidAI/LFM2.5-1.2B-Instruct-GGUF`

#### ASR model

You can download the [ASR model](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) manually and place it in the `models/` directory using the following filename:

```text
models/
└── parakeet-tdt-0.6b-v2.nemo
```

Alternatively, the model will be downloaded automatically on the first run if it is not found in the directory.

#### LLM model

[The GGUF language model](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF) is loaded from Hugging Face using `Llama.from_pretrained()` from the `llama-cpp-python` library.

The model is downloaded automatically on the first run if it is not already available in the local Hugging Face cache. Subsequent runs reuse the cached model, so it does not need to be downloaded again.

The default model configuration is:

- **Repository:** `LiquidAI/LFM2.5-1.2B-Instruct-GGUF`
- **Filename:** `LFM2.5-1.2B-Instruct-Q4_K_M.gguf`
- **Context size:** `4096` tokens

You can customize the repository ID and model filename using the `MODEL_REPO_ID` and `MODEL_FILENAME` environment variables.

### 3. Run the application

On Unix-like systems (Linux and macOS), you can use the commands provided in the `Makefile`.

**Database setup (first-time only):**

Run the following command to create the database:
```bash
make db
```

The database does not need to be recreated every time you run the application. Run this command again only when a project update requires changes to the database.

**Start the application using Make:**

- start the Listen and Repeat task:
```bash
make repetition
```
- start the Take an Interview task:
```bash
make interview
```

**Alternatively, you can launch the application directly using `uv`:**

First, create the database if this is the first launch:
```bash
uv run python -m scripts/create_db.py
```

Then start the desired task:

- Listen and Repeat task:
```bash
uv run python -m src.start.py repetition
```
- Take an Interview task:
```bash
uv run python -m src.start.py interview
```

After the audio recordings are transcribed, the application prepares the following input for the feedback generation module:

#### Input

```bash
"answers": [
    {
      "answer_id": 1,
      "db_task": 'Thank you for speaking with me today. Now, think back to...',
      "answer_text": 'The last big event I attended was my cousin’s wedding...'
    },
    {
      "answer_id": 2,
      "db_task": ...,
      "answer_text": ...
     }
]
```

Each answer contains:

- **answer_id:** unique identifier of the answer.
- **db_task:** original task transcript retrieved from the database.
- **answer_text:** transcript of the user's recorded response.

The application then passes the prepared answers and task type (repetition or interview) to the feedback generation module.

#### Output

After feedback generation and validation, `start.py` displays the results in a user-friendly format:

```
Feedback generated!

Task #1:
    Task: Thank you for speaking with me today...
    Your answer: The last big event I attended was my cousin’s wedding...
    Score: 4
    Criteria:
    - fluency: Краткое поведение, хороший темп с паузами, достаточно сложный слова и конструкций.
    - vocabulary and grammar: Хорошая проработка слова и грамматики, но могут быть некоторые ошибки в формизации.
    - organization: Вывод очень понятен, структура ответа проглядывается, но можно короче.

Task #2:
    Task: ...
    Your answer: ...
    Score: ...
    Criteria:
    - fluency: ...
    - vocabulary and grammar: ...
    - organization: ...
...

Total score: ... / 20
```
The output includes:

- **Task #N:** answer number.
- **Task:** original task transcript (if enabled).
- **Your answer:** user's response transcript (if enabled).
- **Score:** score assigned to the answer.
- **Criteria:** individual feedback for each assessment criterion.
- **Total score:** sum of all answer scores and the maximum possible score.

The task transcript and user's answer transcript can be included or omitted using the corresponding command-line 
options (`--output-task-transcript` or `--output-answer-transcript`). The application also supports raw JSON output 
using the `--raw-output` option.

### 4. Environment variables

You can customize model settings by creating a `.env` file in the project root.

If no `.env` file is provided, the default configuration values are used.

Settings available in `constants.py` include:

- `MODEL_REPO_ID` — Hugging Face repository ID of the LLM.
- `MODEL_FILENAME` — GGUF model filename.
- `MODEL_N_CTX` — LLM context size.
- `MODEL_N_THREADS` — number of CPU threads.
- `MODEL_VERBOSE` — enable or disable verbose model output.
- `LLM_TEMPERATURE` — generation temperature.
- `LLM_TOP_K` — top-k sampling parameter.
- `LLM_TOP_P` — top-p sampling parameter.
- `LLM_MAX_TOKENS` — maximum number of generated tokens.


## Data

The project uses publicly available TOEFL Speaking practice materials and scoring guidelines from the following sources:

- **Practice Questions and Answers:** [TOEFL® Speaking Practice Questions and Answers (2026)](https://www.toeflresources.com/speaking-section/toefl-speaking-samples/)
by Michael Goodine. The dataset includes audio recordings, transcripts, and sample questions for both
*Listen and Repeat* and *Take an Interview* tasks.

- **Scoring Criteria:** [How Is TOEFL Speaking Scored in 2026? The Rubric, Decoded](https://www.myspeakingscore.com/blog/how-toefl-speaking-is-scored)
by My Speaking Score. This resource was used as a reference for defining the evaluation criteria and scoring approach
for both speaking task types.

The original materials were adapted and organized into a local dataset for the project. The evaluation criteria were also adapted to support automated feedback generation using a local language model. The resulting scoring system is intended for practice and educational purposes and does not represent an official TOEFL or ETS scoring system.

## Future Development

The following improvements are planned for future releases:

- **Feedback Quality:** Improve the accuracy and consistency of LLM-generated feedback and scoring.
- **Speech Analysis:** Enhance the use of pause metrics and timestamps to provide more detailed feedback on speech 
fluency, timing, and delivery.
- **Task Database Expansion:** Add more practice tasks and audio recordings for both speaking task types and add 
speaking tasks of other international language exams.
- **API Development:** Develop an API to allow integration with external applications and services.

## AI Usage

During the development of this project, the team used several AI tools as assistants for specific development tasks: 
Qwen... ([Qwen](https://chat.qwen.ai/)), DeepSeek-... ([DeepSeek](https://chat.deepseek.com/)), and GPT-6.2 Astra 
([ChatGPT](https://chatgpt.com/)). These tools were used for:

- **Test Development:** Determine which functions and edge cases should be covered by unit tests.
- **LLM Module Architecture:** Refining the overall structure of the LLM module, including some of its components and 
- their responsibilities.
- **Output Validation:** Developing the structure and validation logic of `validators.py`.

All AI-generated code and suggestions were reviewed, tested, and adapted by the team to meet the project's requirements.

## Contributing

We welcome contributions from developers who want to improve Speaking Exam Simulator!
Follow these steps to contribute effectively:

1. Fork the repository

- Click the `Fork` button on GitHub to create your own copy of the project.

2. Clone your fork:

```bash
git clone https://github.com/yourusername/speaking_exam_simulator
```

3. Create a feature branch:

```bash
git checkout -b 'your-feature-name'
```

4. Set up the environment:

- Follow the setup instructions in the `README` to install dependencies and configure your `.env` files.
5. Follow code style and formatting files. Ensure consistent formatting before committing:

```bash
uv run ruff check
```

Alternatively, it is ensured automatically by pre-commit.

6. Use clear commit messages.


7. Write or update tests.


8. Document your changes:

- Update or add `README.md`, `CHANGELOG.md`, or `CONTRIBUTING.md` if needed.
Submit a `Pull Request (PR)`

9. Push your branch and open a PR with:
- A short, clear description of your changes.
- Any related issue numbers (for example, “Closes #12”).
- Screenshots or example outputs (if applicable).
- Participate in Code Review

Respond to feedback, make improvements, and help maintain project quality.



## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**. You can find the full license text in 
the [LICENSE](https://github.com/dkole13/speaking_exam_simulator/blob/main/LICENSE.txt) file.

You are free to use, study, modify, and redistribute this software under the terms of the GNU GPL v3.0.

The license applies only to the original source code developed for this project. Third-party datasets, audio recordings, 
transcripts, pretrained models, and dependencies are subject to their respective licenses and terms of use.
