# Hackerrank MultiModal Agent

An AI-powered system designed to verify visual evidence for damage claims. This agent analyzes submitted images, chat transcripts, and user histories to accurately validate claims across three specific object types: **cars**, **laptops**, and **packages**.

## 🚀 Overview

The Hackerrank MultiModal Agent automates the claim verification process. By using advanced visual language models (VLMs) and multi-modal AI capabilities, it determines whether the provided images support the user's claim, contradict it, or lack sufficient information.

### Key Features
- **Visual Evidence Evaluation:** Analyzes uploaded images to verify if the damage aligns with the user's claim.
- **Contextual Reasoning:** Incorporates claim chat transcripts and user history to make informed decisions.
- **Structured Outputs:** Generates a standardized evaluation report (`output.csv`) detailing evidence standards, risk flags, identified issues, severity, and final claim status.
- **Robust Evaluation:** Built-in scripts to test accuracy and performance against sample datasets.

---

## 📂 Project Structure

```text
.
├── code/                             # Core implementation of the MultiModal Agent
│   ├── main.py                       # Main entry point to run the system
│   └── evaluation/
│       └── main.py                   # Evaluation script to measure performance
├── dataset/                          # Datasets containing claims and images
│   ├── claims.csv                    # Production claims for the agent to process
│   ├── sample_claims.csv             # Sample dataset with expected outputs for testing
│   ├── user_history.csv              # Historical data on user claim frequency/risk
│   ├── evidence_requirements.csv     # Minimum photo requirements for each claim type
│   └── images/                       # Folder containing all related claim images
├── .env                              # Environment variables (API keys)
├── .gitignore                        # Git ignored files and directories
├── problem_statement.md              # Detailed schema and constraints
└── output.csv                        # Final generated predictions from the system
```

---

## ⚙️ Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Srashticodes/Hackerrank_MultiModal_Agent.git
   cd Hackerrank_MultiModal_Agent
   ```

2. **Set up Environment Variables:**
   Make sure you have your API keys ready. A template `.env` file is provided in the repository. Add your credentials to it:
   ```env
   OPENAI_API_KEY=your_key_here
   ANTHROPIC_API_KEY=your_key_here
   GEMINI_API_KEY=your_key_here
   ```

3. **Install Dependencies:**
   (If you are using Python, ensure you install necessary packages. For example, `pip install -r requirements.txt` if available).

---

## 🚀 Usage

To run the main multimodal agent and process the `dataset/claims.csv`:

```bash
python code/main.py
```

This script will read the input data, process the images, evaluate the claims, and output the final predictions to `output.csv`.

### Output Format
The resulting `output.csv` will contain:
- `evidence_standard_met`
- `risk_flags`
- `issue_type` and `object_part`
- `claim_status` (`supported`, `contradicted`, `not_enough_information`)
- `claim_status_justification`
- `severity`

---

## 🧪 Evaluation

To test the system against the provided `sample_claims.csv` and evaluate its accuracy:

```bash
python code/evaluation/main.py
```

The evaluation script provides metrics on how well the agent's logic aligns with expected baseline answers.
