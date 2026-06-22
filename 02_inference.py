"""
02_inference.py
Purpose: Run inference on Test.csv and produce submission CSV.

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
import json
import sys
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

def load_checkpoint():
    """
    Load previously saved checkpoints.
    """
    if os.path.exists(CHECKPOINT_FILE):
        try:
            df = pd.read_csv(CHECKPOINT_FILE)
            return dict(zip(df['ID'], df['answer']))
        except Exception as e:
            print(f"⚠️ Could not load checkpoint: {e}")
            return {}
    return {}

def save_checkpoint(results_dict):
    """
    Save current progress to checkpoint file.
    """
    df = pd.DataFrame(list(results_dict.items()), columns=['ID', 'answer'])
    df.to_csv(CHECKPOINT_FILE, index=False)

def run_inference():
    """
    Main inference function.
    """
    print("╔══════════════════════════════════════════╗")
    print("║  Zindi Health QA — Inference Pipeline   ║")
    print("╚══════════════════════════════════════════╝")

    os.makedirs(SUBMISSIONS_DIR, exist_ok=True)

    try:
        ollama.list()
    except Exception as e:
        print("❌ ERROR: Ollama is not running. Please run 'ollama serve' in a terminal.")
        sys.exit(1)

    print(f"Model: {OLLAMA_MODEL}")

    if not os.path.exists(TEST_FILE):
        print(f"❌ File not found: {TEST_FILE}. Please place your downloaded Zindi dataset files in the data/ folder.")
        sys.exit(1)
        
    df = pd.read_csv(TEST_FILE)
    
    try:
        cols = detect_columns(df)
    except ValueError as e:
        print(e)
        sys.exit(1)
        
    print(f"Detected column names: ID={cols['id']}, Question={cols['question']}, Language={cols['language']}")
    print(f"Total questions to answer: {len(df)}")

    checkpoint = load_checkpoint()
    print(f"Resuming from checkpoint: {len(checkpoint)} rows already done")

    results_dict = checkpoint.copy()
    
    id_col = cols['id']
    q_col = cols['question']
    lang_col = cols['language']

    if len(df) > 0 and len(checkpoint) == 0:
        sample_row = df.iloc[0]
        sample_lang = get_language_label(sample_row, lang_col, q_col)
        sample_q = sample_row[q_col]
        sample_prompt = build_prompt(sample_q, sample_lang)
        print("\n" + "="*40)
        print("SAMPLE PROMPT (Row 0):")
        print("="*40)
        print(sample_prompt)
        print("="*40)
        print("Waiting 3 seconds before continuing...")
        time.sleep(3)

    print("\n🔄 Generating answers...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating answers"):
        row_id = row[id_col]
        
        if row_id in results_dict:
            continue
            
        question_text = row[q_col]
        language_label = get_language_label(row, lang_col, q_col)
        
        prompt = build_prompt(question_text, language_label)
        
        answer = call_ollama(prompt, OLLAMA_MODEL)
        
        cleaned_answer = answer.strip()
        lower_ans = cleaned_answer.lower()
        if lower_ans.startswith("answer:"):
            cleaned_answer = cleaned_answer[7:].strip()
        elif lower_ans.startswith(f"answer in {language_label.lower()}:"):
            cleaned_answer = cleaned_answer[len(f"answer in {language_label.lower()}:"):].strip()
            
        if cleaned_answer.endswith(")") and "(" in cleaned_answer:
            last_open = cleaned_answer.rfind("(")
            if last_open > len(cleaned_answer) / 2:
                cleaned_answer = cleaned_answer[:last_open].strip()
                
        results_dict[row_id] = cleaned_answer
        
        time.sleep(BATCH_SLEEP)
        
        if (idx + 1) % 10 == 0:
            save_checkpoint(results_dict)
            
    save_checkpoint(results_dict)

    print("💾 Saving submission...")
    submission_records = []
    for row_id in df[id_col]:
        ans = results_dict.get(row_id, "")
        submission_records.append({
            "ID": row_id,
            "TargetRLF1": ans,
            "TargetR1F1": ans,
            "TargetLLM": ans
        })
        
    submission_df = pd.DataFrame(submission_records)
    
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{SUBMISSIONS_DIR}/submission_{timestamp}.csv"
    submission_df.to_csv(filename, index=False)
    
    if os.path.exists(SAMPLE_FILE):
        sample_df = pd.read_csv(SAMPLE_FILE)
        sub_ids = sorted(submission_df['ID'].astype(str).tolist())
        samp_ids = sorted(sample_df['ID'].astype(str).tolist())
        if sub_ids != samp_ids:
            print("⚠️ WARNING: Submission IDs do not exactly match SampleSubmission IDs.")
            missing = set(samp_ids) - set(sub_ids)
            extra = set(sub_ids) - set(samp_ids)
            if missing:
                print(f"Missing IDs: {list(missing)[:5]}...")
            if extra:
                print(f"Extra IDs: {list(extra)[:5]}...")
        else:
            print("✅ Checked: Submission IDs match SampleSubmission.csv perfectly.")

    print("✅ Done!")
    print(f"Submission saved to: {filename}")
    print(f"Total rows: {len(submission_df)}")
    print("Preview (first 3 rows):")
    print(submission_df.head(3))
    
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)

if __name__ == "__main__":
    run_inference()
