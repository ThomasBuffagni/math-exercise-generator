# Math Exercise Generator

This project uses UV, installation instructions available [here](https://docs.astral.sh/uv/getting-started/installation/).

## Getting Started

1. Get a free Gemini API key [here](https://aistudio.google.com/app/apikey)
2. Open `agent/.env` and replace "PASTE_YOUR_ACTUAL_API_KEY_HERE" with the api key
3. Create a virtual environment with necessary dependencies with the following terminal command `uv sync`
4. Activate the newly created virtual environment with `source .venv/bin/activate`
5. Use `adk web` to start a chat. Click on the link displayed in your terminal
6. Type "angle inscrit dans un cercle" and observe the agent generating an exercise

## Working On The Agent

The agent's definition can be found in `agent/loop_agent.py`.

You can change the version of the LLM with one of the following:
- `gemini-2.5-flash-lite` (current version)
- `gemini-2.5-flash`
- `gemini-2.5-pro`

The agent is defined with a `SequentialAgent` (line 155 of `loop_agent.py`) with 2 sub-agents: an "initial writer" and a "refinement loop". The refinement loop is itself defined with a `LoopAgent` (line 143) and composed of 2 sub-agents: a critic and a refiner.

The flow to generate an exercise is:
1. Write an initial version from the theme provided by the user

2. Enter the refinement loop for a maximum of N iterations or until the critic agent is satisfied

    2.1 Evaluate the exercise

    2.2 Improve the exercise based on the critic or exit the loop

You can change the maximum number of iterations on line 150.

All 3 sub-agents have different prompts defined at the top of the file: `initial_writer_prompt`, `evaluator_prompt`, `refiner_prompt`.
Play with the different prompts and have fun!