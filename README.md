# Agentic LLM Router and Arbitration Engine

Ask several large language models the same question, break their answers into individual claims, and keep only the claims they agree on.

The engine sends one prompt to multiple LLM providers, splits each response into claims, groups claims that mean the same thing using sentence embeddings, and returns a merged answer with a confidence score. It is a research prototype, not a production service.

## How it works

```mermaid
flowchart TD
    Q[Question] --> I[Interpreter agent<br/>concept, intent, difficulty, keywords]
    Q --> P[Canonical prompt]
    P --> B[Cohere]
    P --> C[Groq]
    B --> E[Claim extraction]
    C --> E
    E --> S[Semantic clustering<br/>all-MiniLM-L6-v2]
    S --> A[Agreement table<br/>which models support each claim]
    A --> F[Confidence score]
    A --> M[Merged answer]
```

1. **Interpret**: rules and regular expressions tag the question with a concept, intent, difficulty and keywords. The tags are returned in the result; they do not yet change the prompt or choose a model.
2. **Query**: each model receives the same prompt from `prompts/canonical_prompt.txt`, one after the other.
3. **Extract**: each response is split into sentences. Sentences that are too short, open with an opinion or connecting phrase, or lack a common verb are dropped.
4. **Cluster**: claims are embedded and grouped by cosine similarity, so differently worded versions of a claim can count as one.
5. **Arbitrate**: each group is labelled supported, disputed or unanimous.
6. **Answer**: supported claims are joined into the final answer.

If one provider fails, the pipeline continues with the others. It raises an error only when all of them fail.

## Models

| Function | Provider | Default model | API key | Used in the pipeline |
|---|---|---|---|---|
| `call_llm_a` | OpenAI | `gpt-3.5-turbo` | `OPENAI_API_KEY` | No, only by the optional HyDE agent |
| `call_llm_b` | Cohere | `command-a-03-2025` | `COHERE_API_KEY` | Yes |
| `call_llm_c` | Groq | `llama-3.1-8b-instant` (retired, see [step 3](#3-update-the-groq-model)) | `GROQ_API_KEY` | Yes |

## Getting started

You need Python 3.10 or newer, a [Cohere API key](https://dashboard.cohere.com/api-keys) and a [Groq API key](https://console.groq.com/keys).

### 1. Clone and install

```bash
git clone https://github.com/Snehapandit2224/Agentic-LLM-Router-and-Arbitration-Engine.git arbitration_engine
cd arbitration_engine

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt sentence-transformers scikit-learn
```

Keep the folder name `arbitration_engine`: the tests and examples import the project by that name. `sentence-transformers` and `scikit-learn` are required but not yet listed in `requirements.txt`.

The embedding model is downloaded from Hugging Face the first time you run the project, so that run needs internet access and takes longer.

### 2. Add your API keys

Create a file named `.env` in the project root:

```env
COHERE_API_KEY=your-cohere-key
GROQ_API_KEY=your-groq-key
OPENAI_API_KEY=unused
```

The command-line demo refuses to start unless all three are set, but the pipeline never calls OpenAI, so a placeholder is enough. Use a real OpenAI key only if you call the HyDE agent. `.env` is already in `.gitignore`.

### 3. Update the Groq model

Groq shut down `llama-3.1-8b-instant` for free and developer accounts on August 16, 2026 and recommends `openai/gpt-oss-20b` instead ([Groq deprecations](https://console.groq.com/docs/deprecations)). In `agents/llm_clients.py`, change the default in `call_llm_c`:

```python
def call_llm_c(prompt: str, model: str = "openai/gpt-oss-20b", max_tokens: int = 1000) -> str:
```

Without this change the Groq call fails on those accounts and you get an answer from Cohere alone, with nothing to arbitrate.

### 4. Run the demo

```bash
python pipeline/run_pipeline.py
```

Type a question at the prompt, or `exit` to quit. After each answer you can save the full result as JSON.

## Use it from Python

Run this from the project root:

```python
from pipeline import run_pipeline

result = run_pipeline("What is photosynthesis?")

print(result["final_answer"])
print(result["basic_confidence"])
print(result["disputed_claims"])
```

To use your own prompt, pass a template file that contains `{question}`:

```python
from pipeline import ArbitrationPipeline

pipeline = ArbitrationPipeline(canonical_prompt_path="my_prompt.txt")
result = pipeline.run("How does quantum entanglement work?")
```

To add or swap a model, edit the `llm_clients` dictionary. Each value is a function that takes a prompt and returns text:

```python
from agents import call_llm_a

pipeline.llm_clients["openai"] = call_llm_a   # needs a real OPENAI_API_KEY
```

## Result fields

| Field | Description |
|---|---|
| `question` | The original question |
| `interpreter_metadata` | Concept, intent, difficulty and keywords |
| `llm_responses` | Raw response from each model |
| `claim_sets` | Claims extracted from each model |
| `agreement_table` | Each claim and the models that support it |
| `supported_claims` | Claims backed by at least two models, plus any unanimous claims |
| `unanimous_claims` | Claims with the highest level of support found in this run |
| `disputed_claims` | Claims backed by only one model |
| `final_answer` | Supported claims joined in alphabetical order |
| `basic_confidence` | Supported claims ÷ total claims |
| `confidence_score` | Weighted score (see [Known issues](#known-issues)) |
| `confidence_interpretation` | Text label for `confidence_score` |
| `pairwise_agreement` | Share of claim groups that each pair of models has in common |
| `statistics` | Claim counts and the models that responded |

## Confidence scoring

`confidence_score` is meant to reward agreement and apply a half-weight penalty to disputed claims:

```
(unanimous + supported) / (unanimous + supported + 0.5 × disputed)
```

| Score | Label |
|---|---|
| 0.90 and above | Very High |
| 0.75 to 0.89 | High |
| 0.60 to 0.74 | Moderate |
| 0.40 to 0.59 | Low |
| Below 0.40 | Very Low |

`ConfidenceScorer` also has entropy-based and composite scores, which the pipeline does not use.

Claims are grouped at a cosine similarity of 0.8 for the agreement table and 0.6 for pairwise agreement, so the two can give different pictures of the same run.

## Known issues

- **`confidence_score` is currently unreliable.** `compute_advanced_confidence` passes its arguments to `compute_weighted_confidence` in the wrong order, so the score rises with disagreement. With two models and ten claims, one shared claim scores 0.952 and ten shared claims score 0.667.
- **Total disagreement looks like consensus.** "Unanimous" is measured against the best-supported claim in the run, not the number of models. If no claim is shared, or only one model responds, every claim is marked unanimous and included in the final answer. This also makes `basic_confidence` 1.0, so check `pairwise_agreement` and `statistics["llms_used"]` as well.
- **`pip install .` does not produce a working command.** The `arbitration-engine` command fails with `No module named 'arbitration_engine'`. Run the project from source.
- **Two of the 28 tests fail.** See [Tests](#tests).

## Limitations

- Models are called one at a time, with a 30-second timeout and no retries or caching.
- Claims are whole sentences found with simple English-only rules, so some valid facts are missed.
- Agreement is not proof: models can share the same mistake.
- The final answer is a list of claims, not rewritten prose.

## Tests

Run these from the folder that contains `arbitration_engine`:

```bash
pip install pytest
python -m pytest arbitration_engine/tests.py -v
python -m arbitration_engine.examples
```

The tests and the default examples make no API calls. Currently 26 of 28 tests pass. The failures are `test_extract_concept_scientific` (the plural "molecules" is not recognised) and `test_extract_multiple_claims` ("orbits" is not in the list of verbs).

## Project structure

```
arbitration_engine/
├── agents/
│   ├── interpreter_agent.py    # Tags the question
│   ├── hyde_agent.py           # Optional HyDE generator, not in the pipeline
│   └── llm_clients.py          # OpenAI, Cohere and Groq clients
├── arbitration/
│   ├── claim_extractor.py      # Splits responses into claims
│   ├── semantic_cluster.py     # Groups claims by cosine similarity
│   ├── agreement_engine.py     # Embeddings and agreement table
│   └── confidence_scorer.py    # Confidence formulas
├── pipeline/
│   └── run_pipeline.py         # Pipeline and command-line demo
├── prompts/
│   └── canonical_prompt.txt    # Prompt sent to every model
├── a.py                        # Quick check of the Cohere and Groq keys
├── examples.py
├── tests.py
├── requirements.txt
└── setup.py
```

## Troubleshooting

| Problem | What to do |
|---|---|
| `No module named 'sentence_transformers'` or `'sklearn'` | Run `pip install sentence-transformers scikit-learn` |
| `No module named 'arbitration_engine'` | Check the folder name, and run tests and examples from its parent folder |
| `Missing required environment variables` | Add all three keys to `.env` in the project root |
| Groq returns a model error | [Update the Groq model](#3-update-the-groq-model) |
| `All LLM calls failed` | Read the per-provider errors below the message, then check your keys, rate limits and connection |

## Roadmap

- Fix the scoring and unanimity issues above
- Use the interpreter's output to route questions to suitable models
- Call models in parallel, with retries and caching
- Rewrite the agreed claims into a readable answer

## License

For research and educational use.
