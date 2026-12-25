# MindTrack-AI

MindTrack-AI is an interactive **Streamlit dashboard** for exploring how a model estimates mental health risk in simulated scenarios. Change one input, compare the result with a baseline, and see how estimated state probabilities evolve over time.

> [!IMPORTANT]
> This project is an educational simulation. Use fictional inputs only. The dashboard has not been clinically validated and should not be used for diagnosis or treatment decisions.

[Quick start](#quick-start) · [Try a scenario](#try-a-scenario) · [Dashboard guide](#dashboard-guide)

## Quick start

Download or clone the repository. Open a terminal in the folder containing `app.py` and `requirements.txt`. You’ll need Python 3 with pip.

**1. Create and activate a virtual environment.** Choose the commands for your operating system.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**2. Install the dependencies and launch the dashboard.**

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) or use the local URL printed in your terminal. Press **Ctrl+C** in the terminal to stop the app.

## Try a scenario

**Which input has the biggest effect on the model’s estimate?**

1. In **Scenario Lab**, choose a preset and run it to establish a baseline.
2. Find the longest bar in the sensitivity tornado chart. It shows which input produced the largest change across the values tested.
3. Change only that input and run the scenario again. Compare the two estimates in the run history.
4. Export the CSV report to review the results outside the dashboard.

The ranking describes how the model responds to the chosen scenario. It does not establish what causes changes in a person’s mental health.

## Dashboard guide

| Question | Where to look | What to check |
| --- | --- | --- |
| What does the model estimate for this scenario? | Risk gauge and automatic insights | Read the estimate alongside the generated summary. |
| How do the inputs compare? | Evidence radar | Look for differences in the input profile across scenarios. |
| How do estimates change over time? | Hidden Markov Model (HMM) stacked area chart and heatmap | Follow one state across time or compare all states at a single time step. |
| Where do the models differ? | Bayesian Network (BN) vs. Naive Bayes (NB) metrics | Compare the two models one risk class at a time. |

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit entry point and dashboard interface |
| `model.py` | Model logic |
| `validation.py` | Model evaluation and validation routines |
| `requirements.txt` | Python dependencies |
