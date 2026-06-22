"""
03_validate.py
Purpose: Local validation using Val.csv BEFORE submitting.
Helps estimate ROUGE score without wasting submission quota.

Order of Execution:
Step 1: pip install -r requirements.txt
Step 2: python 01_explore.py        <- check your data structure
Step 3: python 03_validate.py       <- test quality before submitting  
Step 4: python 02_inference.py      <- generate final submission
Step 5: Upload submissions/submission_XXXXXX.csv to Zindi
"""

import ollama
import pandas as pd
import os
import time
import datetime
from tqdm import tqdm
from rouge_score import rouge_scorer
import sys
import argparse
from config import *
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

def detect_columns(df):
    """
    Detect question, answer, language, and ID columns using fuzzy name matching.
    """
    cols = [c.lower() for c in df.columns]
    
    question_col = None
    for kw in ['question', 'query', 'input', 'text', 'q']:
        for orig, lower in zip(df.columns, cols):
            if kw in lower:
                question_col = orig
                break
        if question_col: break
        
    answer_col = None
    for kw in ['answer', 'response', 'output', 'a', 'target']:
        for orig, lower in zip(df.columns, cols):
            if kw in lower:
                answer_col = orig
                break
        if answer_col: break

    language_col = None
    for kw in ['language', 'lang', 'locale']:
        for orig, lower in zip(df.columns, cols):
            if kw in lower:
                language_col = orig
                break
        if language_col: break
        
    id_col = None
    for kw in ['id', 'index']:
        for orig, lower in zip(df.columns, cols):
            if kw in lower or kw.upper() in orig:
                id_col = orig
                break
        if id_col: break
        
    if not id_col:
        raise ValueError(f"❌ Could not auto-detect ID column. Available columns: {list(df.columns)}")
    if not question_col:
        raise ValueError(f"❌ Could not auto-detect question column. Available columns: {list(df.columns)}")
        
    return {
        "id": id_col,
        "question": question_col,
        "answer": answer_col,
        "language": language_col
    }

def get_language_label(row, lang_col, q_col=None):
    """
    Get the language label for a row. Detects from question text if column not present.
    """
    if lang_col and lang_col in row and pd.notna(row[lang_col]):
        lang_val = str(row[lang_col]).lower()
        return LANGUAGE_MAP.get(lang_val, str(row[lang_col]))
    
    if q_col and q_col in row:
        try:
            detected_lang = detect(str(row[q_col]))
            return LANGUAGE_MAP.get(detected_lang, "the same language as the question")
        except:
            return "the same language as the question"
    return "the same language as the question"

def build_prompt(question, language):
    """
    Build the prompt for the Ollama model.
    """
    prompt = f"""You are a knowledgeable and compassionate health assistant specializing in 
maternal health, sexual health, and reproductive health for communities in 
Sub-Saharan Africa.

Your task: Answer the health question below accurately and clearly.

STRICT RULES you must follow:
1. You MUST write your answer ENTIRELY in {language}. 
   Do not switch to English or any other language.
2. Your answer must be factually accurate and medically sound.
3. Use simple, clear language that a person without medical training can understand.
4. Be complete but concise — aim for 2 to 5 sentences.
5. Do NOT include any preamble like "Sure!" or "Of course!" 
   — go directly to the answer.
6. Do NOT repeat the question in your answer.
7. If the question is about a sensitive topic, respond respectfully and 
   without judgment.

Question ({language}): {question}

Answer in {language}:"""
    return prompt

def call_ollama(prompt, model, max_retries=3):
    """
    Call Ollama API to generate a response.
    """
    for attempt in range(max_retries):
        try:
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": TEMPERATURE, "num_predict": MAX_TOKENS}
            )
            return response['message']['content'].strip()
        except Exception as e:
            print(f"⚠️ Attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                return "[ERROR: model failed to generate answer]"
    return "[ERROR: model failed to generate answer]"

def compute_rouge(predictions, references):
    """
    Compute ROUGE scores.
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=False)
    
    rouge1_f1_scores = []
    rougeL_f1_scores = []
    
    for pred, ref in zip(predictions, references):
        pred_str = str(pred)
        ref_str = str(ref)
        scores = scorer.score(ref_str, pred_str)
        rouge1_f1_scores.append(scores['rouge1'].fmeasure)
        rougeL_f1_scores.append(scores['rougeL'].fmeasure)
        
    return {
        "rouge1_f1_mean": sum(rouge1_f1_scores) / len(rouge1_f1_scores) if rouge1_f1_scores else 0.0,
        "rougeL_f1_mean": sum(rougeL_f1_scores) / len(rougeL_f1_scores) if rougeL_f1_scores else 0.0,
        "rouge1_f1_scores": rouge1_f1_scores,
        "rougeL_f1_scores": rougeL_f1_scores
    }

def run_validation(sample_size=50):
    """
    Main validation function.
    """
    print("╔══════════════════════════════════════════╗")
    print("║  Zindi Health QA — Local Validation     ║")
    print("╚══════════════════════════════════════════╝")

    os.makedirs(SUBMISSIONS_DIR, exist_ok=True)

    if not os.path.exists(VAL_FILE):
        print(f"❌ File not found: {VAL_FILE}. Please place your downloaded Zindi dataset files in the data/ folder.")
        sys.exit(1)
        
    df = pd.read_csv(VAL_FILE)
    
    try:
        cols = detect_columns(df)
    except ValueError as e:
        print(e)
        sys.exit(1)
        
    if not cols['answer']:
        print("❌ Could not auto-detect answer column in Val.csv.")
        sys.exit(1)

    id_col = cols['id']
    q_col = cols['question']
    ans_col = cols['answer']
    lang_col = cols['language']

    actual_sample_size = min(sample_size, len(df))
    df_sampled = df.sample(n=actual_sample_size, random_state=42)
    print(f"Running validation on {actual_sample_size} sampled rows from Val.csv")

    predictions = []
    references = []
    results_records = []

    print("\n🔄 Running validation...")
    for idx, row in tqdm(df_sampled.iterrows(), total=len(df_sampled), desc="Validating"):
        row_id = row[id_col]
        question_text = row[q_col]
        reference_answer = row[ans_col]
        language_label = get_language_label(row, lang_col, q_col)
        
        prompt = build_prompt(question_text, language_label)
        
        predicted_answer = call_ollama(prompt, OLLAMA_MODEL)
        
        # Clean answer
        cleaned_answer = predicted_answer.strip()
        lower_ans = cleaned_answer.lower()
        if lower_ans.startswith("answer:"):
            cleaned_answer = cleaned_answer[7:].strip()
        elif lower_ans.startswith(f"answer in {language_label.lower()}:"):
            cleaned_answer = cleaned_answer[len(f"answer in {language_label.lower()}:"):].strip()
            
        if cleaned_answer.endswith(")") and "(" in cleaned_answer:
            last_open = cleaned_answer.rfind("(")
            if last_open > len(cleaned_answer) / 2:
                cleaned_answer = cleaned_answer[:last_open].strip()
            
        predictions.append(cleaned_answer)
        references.append(reference_answer)
        
        results_records.append({
            "ID": row_id,
            "question": question_text,
            "language": language_label,
            "reference_answer": reference_answer,
            "predicted_answer": cleaned_answer
        })
        
        time.sleep(BATCH_SLEEP)

    print("📊 Computing ROUGE scores...")
    rouge_results = compute_rouge(predictions, references)
    
    for i in range(len(results_records)):
        results_records[i]["rouge1_f1"] = rouge_results["rouge1_f1_scores"][i]
        results_records[i]["rougeL_f1"] = rouge_results["rougeL_f1_scores"][i]

    print("\n════════════════════════════")
    print("   LOCAL VALIDATION RESULTS")
    print("════════════════════════════")
    print(f"  Samples evaluated : {actual_sample_size}")
    print(f"  Model used        : {OLLAMA_MODEL}")
    print(f"  ROUGE-1 F1 (mean) : {rouge_results['rouge1_f1_mean']:.4f}")
    print(f"  ROUGE-L F1 (mean) : {rouge_results['rougeL_f1_mean']:.4f}")
    print("════════════════════════════")
    print("Note: LLM-as-a-Judge cannot be computed locally.")
    print("These scores are approximate — actual Zindi scores may differ.\n")

    results_df = pd.DataFrame(results_records)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{SUBMISSIONS_DIR}/validation_{timestamp}.csv"
    results_df.to_csv(filename, index=False)
    print(f"💾 Detailed results saved to: {filename}")

    results_df_sorted = results_df.sort_values(by="rouge1_f1", ascending=True)
    worst = results_df_sorted.head(3)
    
    print("\n⚠️ Worst 3 predictions (lowest ROUGE-1 F1):")
    for i, (_, row) in enumerate(worst.iterrows()):
        print(f"\n--- Worst {i+1} ---")
        print(f"ID: {row['ID']} | ROUGE-1 F1: {row['rouge1_f1']:.4f}")
        print(f"Question: {row['question']}")
        print(f"Reference: {row['reference_answer']}")
        print(f"Predicted: {row['predicted_answer']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run local validation for Zindi Health QA Challenge.")
    parser.add_argument("--samples", type=int, default=50, help="Number of samples to evaluate")
    args = parser.parse_args()
    run_validation(sample_size=args.samples)
