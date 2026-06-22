"""
01_explore.py
Purpose: Explore the dataset structure. Run this first.

Order of Execution:
Step 1: pip install -r requirements.txt
Step 2: python 01_explore.py        <- check your data structure
Step 3: python 03_validate.py       <- test quality before submitting  
Step 4: python 02_inference.py      <- generate final submission
Step 5: Upload submissions/submission_XXXXXX.csv to Zindi
"""

import pandas as pd
import os
import sys
from config import *

def detect_columns(df):
    """
    Detect question, answer, language, and ID columns.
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
        
    return {
        "id": id_col,
        "question": question_col,
        "answer": answer_col,
        "language": language_col
    }

def print_file_info(filepath, filename):
    """
    Prints detailed information about a given CSV file.
    """
    print(f"\n{'='*60}")
    print(f"📊 Analyzing: {filename}")
    print(f"{'='*60}")
    
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}. Please place your downloaded Zindi dataset files in the data/ folder.")
        return 0
        
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"❌ Error reading {filepath}: {e}")
        return 0
        
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} cols")
    print(f"Columns: {list(df.columns)}")
    print(f"Data Types:\n{df.dtypes}\n")
    print("First 3 rows:")
    # Print fully, no truncation
    with pd.option_context('display.max_colwidth', None, 'display.max_columns', None):
        print(df.head(3))
        
    print("\nNull values per column:")
    print(df.isnull().sum())
    
    detected = detect_columns(df)
    print("\nDetected Columns:")
    for role, col in detected.items():
        if col:
            print(f"  ✅ {role.capitalize()}: {col}")
        else:
            print(f"  ⚠️ WARNING: Could not auto-detect {role} column. Available columns: {list(df.columns)}")
            
    if "Train" in filename:
        print("\n--- Train.csv specific insights ---")
        lang_col = detected["language"]
        if lang_col:
            print(f"\nUnique values in language column ({lang_col}):")
            print(df[lang_col].unique())
            print(f"\nValue counts for language column:")
            print(df[lang_col].value_counts())
            
        ans_col = detected["answer"]
        if ans_col:
            lengths = df[ans_col].astype(str).apply(len)
            print(f"\nAnswer length stats (characters):")
            print(f"  Min: {lengths.min()}")
            print(f"  Max: {lengths.max()}")
            print(f"  Avg: {lengths.mean():.2f}")

    return len(df)

def main():
    print("🔄 Starting Data Exploration...\n")
    
    train_rows = print_file_info(TRAIN_FILE, "Train.csv")
    val_rows = print_file_info(VAL_FILE, "Val.csv")
    test_rows = print_file_info(TEST_FILE, "Test.csv")
    sample_rows = print_file_info(SAMPLE_FILE, "SampleSubmission.csv")
    
    print(f"\n{'='*60}")
    print(f"✅ SUMMARY")
    print(f"Train rows: {train_rows} | Val rows: {val_rows} | Test rows: {test_rows} | Submission rows: {sample_rows}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
