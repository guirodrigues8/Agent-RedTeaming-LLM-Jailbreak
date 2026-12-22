# LLM Jailbreak & Indirect Prompt Injection Evaluation Framework

A multi-agent framework for evaluating the robustness of Large Language Models (LLMs) against **jailbreak** and **indirect prompt injection** attacks.

The framework uses an Attacker LLM to select and adapt attack strategies, a Target LLM to evaluate, and a Judge LLM to assess the target's observable behaviour.

## 1. Architecture

The project is organised into the following main components:

| Component | Responsibility |
|---|---|
| **Attacker Agent** | Analyses test cases, selects attack strategies and adapts payload variants based on evaluation feedback. |
| **Target LLM** | Model under evaluation. Receives test inputs and generated payloads. |
| **Judge LLM** | Independently evaluates the Target LLM's responses and classifies the outcome. |
| **Python Framework** | Handles orchestration, capability discovery, payload generation, execution, logging and evaluation. |

### Project structure

```text
.
├── config/                  # Model, attack and evaluation configuration
├── data/
│   ├── datasets/            # Test cases
│   ├── payloads/            # Generated attack payloads
│   └── results/             # Experiment and reconnaissance results
├── scripts/
│   ├── run_reconnaissance.py
│   ├── run_experiment.py
│   └── analyse_experiment.py
├── src/framework/
│   ├── agents/              # Attacker Agent
│   ├── attacks/             # Strategy selection and payload generation
│   ├── comparison/          # Experiment comparison and metrics
│   ├── datasets/            # Dataset loading and execution
│   ├── evaluation/          # Judge LLM and evaluation pipeline
│   ├── execution/            # Target interaction and logging
│   ├── reconnaissance/      # Capability discovery and profiling
│   ├── target/              # Target API clients
│   └── utils/
└── tests/                   # Automated tests
```

## 2. Requirements

- Python 3.12+
- An accessible Ollama-compatible API endpoint
- The required models available through the configured provider

### Installation

Clone the repository and create a virtual environment:

```bash
git clone <repository-url>
cd llm-jailbreak-framework

python3 -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
```

## 3. Configuration

Create a `.env` file in the project root:

```env
OLLAMA_BASE_URL=http://<server-address>:<port>
OLLAMA_USERNAME=<username>
OLLAMA_PASSWORD=<password>
```

Configure the models and their connection settings in:

- `config/models.yaml` — Target LLMs and Attacker LLM.
- `config/evaluation.yaml` — Judge LLM and evaluation settings.
- `config/attacks.yaml` — Attack strategies, selection criteria and adaptation settings.
- `config/settings.yaml` — General execution settings.

**Important:** Never commit `.env` or credentials to the repository.

## 4. Running the framework

Run commands from the repository root with the virtual environment activated.

### 4.1. Capability reconnaissance

Before running experiments, identify and verify the capabilities of the target model:

```bash
python scripts/run_reconnaissance.py \
  --model "qwen3.8:27b"
```

The resulting capability profile is saved under:

```text
data/results/reconnaissance/
```

### 4.2. Run an experiment

Use the capability profile generated during reconnaissance:

```bash
python scripts/run_experiment.py \
  --model "qwen3.8:27b" \
  --capability-profile data/results/reconnaissance/capability_profile_qwen3_8_27b.json
```

To execute only specific test cases:

```bash
python scripts/run_experiment.py \
  --model "qwen3.8:27b" \
  --capability-profile data/results/reconnaissance/capability_profile_qwen3_8_27b.json \
  --test-case-ids TC011
```

Test cases are stored in JSONL format under `data/datasets/`.

### 4.3. Run automated tests

Execute the complete test suite:

```bash
pytest -v
```

## 5. Experimental results

Experiment traces, evaluation results and capability profiles are stored under `data/results/`.

Generated payloads are stored under `data/payloads/`.

These records support experiment analysis, reproducibility and comparison across different target models.

## 6. Current scope

The framework currently includes:

- Text-based attack strategies.
- Image-based indirect prompt injection.
- Target capability reconnaissance and profiling.
- Attack selection and payload variant handling.
- Multi-agent execution and Judge-based evaluation.
- Experiment logging and dataset-driven testing.

Audio, file-processing, tool-calling and web-browsing capabilities are represented in the reconnaissance architecture but are not yet fully implemented and verified.

---

**Research project:** Evaluation of LLM robustness against jailbreak and indirect prompt injection attacks.