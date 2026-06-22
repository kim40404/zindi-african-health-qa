"""
Configuration file for Zindi Health QA Challenge.

Order of Execution:
Step 1: pip install -r requirements.txt
Step 2: python 01_explore.py        <- check your data structure
Step 3: python 03_validate.py       <- test quality before submitting  
Step 4: python 02_inference.py      <- generate final submission
Step 5: Upload submissions/submission_XXXXXX.csv to Zindi
"""

OLLAMA_MODEL = "qwen2.5:7b"       # change to "aya-expanse" if available
OLLAMA_HOST  = "http://localhost:11434"

DATA_DIR     = "data"
TRAIN_FILE   = "data/Train.csv"
VAL_FILE     = "data/Val.csv"
TEST_FILE    = "data/Test.csv"
SAMPLE_FILE  = "data/SampleSubmission.csv"
SUBMISSIONS_DIR = "submissions"

MAX_TOKENS   = 512     # max tokens for generated answer
TEMPERATURE  = 0.1     # low = more deterministic, better for factual QA
BATCH_SLEEP  = 0.5     # seconds to sleep between requests (avoid overload)

CHECKPOINT_FILE = "submissions/checkpoint.csv"  # resume support

LANGUAGE_MAP = {
    "luganda"  : "Luganda",
    "lg"       : "Luganda",
    "kiswahili": "Kiswahili (Swahili)",
    "swahili"  : "Kiswahili (Swahili)",
    "sw"       : "Kiswahili (Swahili)",
    "akan"     : "Akan",
    "ak"       : "Akan",
    "amharic"  : "Amharic",
    "am"       : "Amharic",
}
