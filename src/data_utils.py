"""
data_utils.py — Verified dataset loaders for Nepali NLP tasks
Datasets: opus-100 (translation), xlsum (summarization), xquad (QA)
These are all confirmed working on Kaggle free T4.
"""

import json
import re
from pathlib import Path
from datasets import load_dataset


# ─────────────────────────────────────────────
# PROMPT TEMPLATES
# CRITICAL: Must be IDENTICAL at train AND inference time
# Using simple ### format — works reliably with both Qwen3 and Llama
# ─────────────────────────────────────────────

def format_translation(src: str, tgt: str = None, tokenizer=None) -> str:
    eos = tokenizer.eos_token if tokenizer else "</s>"
    prompt = f"""### Task: Translate the following English text to Nepali.

### English:
{src.strip()}

### Nepali:
"""
    if tgt is not None:
        prompt += tgt.strip() + eos
    return prompt


def format_summarization(article: str, summary: str = None, tokenizer=None) -> str:
    eos = tokenizer.eos_token if tokenizer else "</s>"
    prompt = f"""### Task: Summarize the following Nepali news article in Nepali.

### Article:
{article.strip()}

### Summary:
"""
    if summary is not None:
        prompt += summary.strip() + eos
    return prompt


def format_qa(context: str, question: str, answer: str = None, tokenizer=None) -> str:
    eos = tokenizer.eos_token if tokenizer else "</s>"
    prompt = f"""### Task: Answer the question based on the given context in Nepali.

### Context:
{context.strip()}

### Question:
{question.strip()}

### Answer:
"""
    if answer is not None:
        prompt += answer.strip() + eos
    return prompt


# ─────────────────────────────────────────────
# CLEANING HELPERS
# ─────────────────────────────────────────────

def is_valid_translation_pair(src: str, tgt: str,
                               min_chars: int = 10,
                               max_chars: int = 300) -> bool:
    if not src or not tgt:
        return False
    if len(src) < min_chars or len(tgt) < min_chars:
        return False
    if len(src) > max_chars or len(tgt) > max_chars:
        return False
    # Nepali side must have Devanagari
    if not re.search(r'[\u0900-\u097F]', tgt):
        return False
    return True


def is_valid_summarization(article: str, summary: str,
                            min_article: int = 100,
                            max_article: int = 3000,
                            min_summary: int = 20) -> bool:
    if not article or not summary:
        return False
    if len(article) < min_article or len(article) > max_article:
        return False
    if len(summary) < min_summary:
        return False
    return True


# ─────────────────────────────────────────────
# DATASET LOADERS — ALL VERIFIED ON KAGGLE
# ─────────────────────────────────────────────

def load_translation_data(n_train: int = 5000, n_val: int = 500, tokenizer=None):
    """
    Dataset: Helsinki-NLP/opus-100 config ne-en
    - Confirmed working on Kaggle, no auth needed
    - Eval: facebook/flores npi_Deva-eng_Latn (gold standard)
    """
    print("=" * 50)
    print("[Translation] Loading Helsinki-NLP/opus-100 ne-en ...")
    print("=" * 50)

    raw = load_dataset("Helsinki-NLP/opus-100", "ne-en", split="train")

    filtered = []
    for ex in raw:
        src = ex["translation"]["en"]
        tgt = ex["translation"]["ne"]
        if is_valid_translation_pair(src, tgt):
            filtered.append({"src": src, "tgt": tgt})
        if len(filtered) >= (n_train + n_val):
            break

    print(f"[Translation] Filtered: {len(filtered)} pairs")

    train_data = filtered[:n_train]
    val_data = filtered[n_train:n_train + n_val]

    train_formatted = [
        {"text": format_translation(x["src"], x["tgt"], tokenizer)}
        for x in train_data
    ]
    val_formatted = [
        {"text": format_translation(x["src"], x["tgt"], tokenizer),
         "src": x["src"], "tgt": x["tgt"]}
        for x in val_data
    ]

    # flores200 test set — gold standard benchmark
    print("[Translation] Loading flores200 test set ...")
    try:
        flores = load_dataset("facebook/flores", "npi_Deva-eng_Latn", split="devtest")
        test_formatted = []
        for ex in flores:
            src = ex.get("sentence_eng_Latn", "")
            tgt = ex.get("sentence_npi_Deva", "")
            if src and tgt:
                test_formatted.append({
                    "text": format_translation(src, tgt, tokenizer),
                    "src": src, "tgt": tgt
                })
        print(f"[Translation] flores200 test: {len(test_formatted)} examples")
    except Exception as e:
        print(f"[Warning] flores200 failed ({e}). Using val as test.")
        test_formatted = val_formatted

    print(f"[Translation] Train: {len(train_formatted)}, Val: {len(val_formatted)}, Test: {len(test_formatted)}")
    return train_formatted, val_formatted, test_formatted


def load_summarization_data(n_train: int = 6000, n_val: int = 500, tokenizer=None):
    """
    Dataset: csebuetnlp/xlsum config nepali
    - BBC Nepali articles — highest quality Nepali text available
    - ~8,000 total available, using 6,000 train + 500 val
    - Confirmed working on Kaggle, no auth needed
    """
    print("=" * 50)
    print("[Summarization] Loading csebuetnlp/xlsum nepali ...")
    print("=" * 50)

    raw_train = load_dataset("csebuetnlp/xlsum", "nepali", split="train")
    raw_val   = load_dataset("csebuetnlp/xlsum", "nepali", split="validation")

    def process_split(raw, n):
        results = []
        for ex in raw:
            article = ex.get("text", "")
            summary = ex.get("summary", "")
            if is_valid_summarization(article, summary):
                results.append({"article": article, "summary": summary})
            if len(results) >= n:
                break
        return results

    train_data = process_split(raw_train, n_train)
    val_data   = process_split(raw_val, n_val)

    train_formatted = [
        {"text": format_summarization(x["article"], x["summary"], tokenizer)}
        for x in train_data
    ]
    val_formatted = [
        {"text": format_summarization(x["article"], x["summary"], tokenizer),
         "article": x["article"], "summary": x["summary"]}
        for x in val_data
    ]

    print(f"[Summarization] Train: {len(train_formatted)}, Val: {len(val_formatted)}")
    return train_formatted, val_formatted


def load_qa_data(tokenizer=None):
    """
    Dataset: xquad config xquad.ne
    - Only gold-standard Nepali QA dataset
    - 1,190 examples, 80/20 split
    - Confirmed working on Kaggle, no auth needed
    NOTE: Do NOT use Yunika/Nepali-QA — unverified quality, no standard benchmark
    """
    print("=" * 50)
    print("[QA] Loading xquad xquad.ne ...")
    print("=" * 50)

    raw = load_dataset("xquad", "xquad.ne", split="validation")

    data = []
    for ex in raw:
        context  = ex.get("context", "")
        question = ex.get("question", "")
        answers  = ex.get("answers", {})
        answer_texts = answers.get("text", [])
        if context and question and answer_texts:
            data.append({
                "context": context,
                "question": question,
                "answer": answer_texts[0]
            })

    split_idx  = int(len(data) * 0.8)
    train_data = data[:split_idx]
    val_data   = data[split_idx:]

    train_formatted = [
        {"text": format_qa(x["context"], x["question"], x["answer"], tokenizer)}
        for x in train_data
    ]
    val_formatted = [
        {"text": format_qa(x["context"], x["question"], x["answer"], tokenizer),
         "context": x["context"], "question": x["question"], "answer": x["answer"]}
        for x in val_data
    ]

    print(f"[QA] Train: {len(train_formatted)}, Val: {len(val_formatted)}")
    return train_formatted, val_formatted


# ─────────────────────────────────────────────
# SAVE / LOAD JSONL
# ─────────────────────────────────────────────

def save_jsonl(data: list, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[Saved] {len(data)} examples → {path}")


def load_jsonl(path: str) -> list:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    print(f"[Loaded] {len(data)} examples ← {path}")
    return data
