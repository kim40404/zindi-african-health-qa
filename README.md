# Zindi Multilingual Health Question Answering

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_Inference-black)](https://ollama.ai/)
[![Zindi](https://img.shields.io/badge/Zindi-Challenge-green)](https://zindi.africa/)

This repository contains the solution for the **Multilingual Health Question Answering in Low-Resource African Languages Challenge** hosted by ITU on the Zindi platform.

## 📌 Project Overview
Many communities in Sub-Saharan Africa face challenges accessing reliable healthcare information due to language barriers. Most medical information online is in English or French, while local populations primarily speak indigenous languages. 

This project aims to bridge that gap by building a robust Artificial Intelligence (AI) pipeline that can:
1. **Read and understand** health-related questions (maternal, sexual, and reproductive health) asked in low-resource African languages (Luganda, Kiswahili/Swahili, Akan, Amharic).
2. **Automatically detect** the language used in the query.
3. **Generate accurate, compassionate, and medically sound answers** in the exact same African language using a state-of-the-art Local Large Language Model (LLM).

In the real world, this technology acts as a "Virtual AI Doctor" capable of integrating into SMS or WhatsApp bots to serve rural communities. In the context of the Zindi competition, the goal is to maximize the ROUGE-1, ROUGE-L, and LLM-as-a-Judge scores.

## 🛠️ Tech Stack & Methodology
This solution leverages **Zero-Shot Inference** using local LLMs to prioritize privacy and offline capabilities.
- **Language:** Python
- **AI Inference:** [Ollama](https://ollama.ai/) running `Qwen2.5:7b` (can be easily swapped to `aya-expanse` or others).
- **Libraries:** `pandas`, `langdetect`, `rouge-score`, `tqdm`
- **Methodology:** 
  - Dynamic Prompt Engineering to enforce strict language adherence.
  - Heuristic fallback using `langdetect` when explicit language labels are missing.
  - Automated Checkpointing to prevent data loss during long 7B inference cycles.

## 📂 Repository Structure
- `config.py` - Contains all tunable parameters (Model name, Hyperparameters like Temperature, and Paths).
- `01_explore.py` - Exploratory Data Analysis (EDA) script to validate column structures using fuzzy matching.
- `02_inference.py` - The core pipeline that reads the test set, queries Ollama, cleans the output, maintains checkpoints, and formats the exact 4-column submission file required by Zindi.
- `03_validate.py` - A local validation script to estimate ROUGE-1 and ROUGE-L scores on a small validation sample before submitting.
- `requirements.txt` - Project dependencies.

*(Note: The competition datasets (`data/`) and local outputs (`submissions/`) are ignored via `.gitignore` to keep the repository lightweight.)*

## 🚀 How to Run Locally

### 1. Setup Environment
Ensure you have Python installed, then install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Install and Start Ollama
Download and install [Ollama](https://ollama.ai/). Then, open a terminal and pull the model:
```bash
ollama pull qwen2.5:7b
ollama serve
```

### 3. Run the Pipeline
Ensure your Zindi data files (`Train.csv`, `Val.csv`, `Test.csv`, `SampleSubmission.csv`) are placed in a `data/` directory.

**Step 1: Explore the Data**
```bash
python 01_explore.py
```
**Step 2: Local Validation (Optional but Recommended)**
Test the prompt against the validation set to estimate your ROUGE score.
```bash
python 03_validate.py --samples 50
```
**Step 3: Generate Final Submission**
Run the main inference engine. This will generate a timestamped CSV file in the `submissions/` folder.
```bash
python 02_inference.py
```
