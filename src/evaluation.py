"""
evaluation.py — BLEU (translation), ROUGE (summarization), F1/EM (QA)
"""

import re
import string
from collections import Counter
import sacrebleu
from rouge_score import rouge_scorer
import pandas as pd
from unsloth import FastLanguageModel
from src.data_utils import format_translation, format_summarization, format_qa


def generate_output(model, tokenizer, prompt: str,
                    max_new_tokens: int = 150) -> str:
    """Greedy decoding — use for benchmarking (reproducible)."""
    FastLanguageModel.for_inference(model)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    input_len = inputs["input_ids"].shape[1]

    import torch
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][input_len:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def generate_output_demo(model, tokenizer, prompt: str,
                         max_new_tokens: int = 200) -> str:
    """Sampling mode — use for live demo (natural output)."""
    FastLanguageModel.for_inference(model)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    input_len = inputs["input_ids"].shape[1]

    import torch
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][input_len:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def evaluate_translation(model, tokenizer, val_data: list, n_samples: int = 100) -> dict:
    print(f"[Eval] Translation BLEU on {n_samples} samples ...")
    hypotheses, references = [], []

    for ex in val_data[:n_samples]:
        prompt = format_translation(ex["src"])
        pred = generate_output(model, tokenizer, prompt, max_new_tokens=150)
        hypotheses.append(pred)
        references.append(ex["tgt"])

    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    result = {
        "bleu": round(bleu.score, 2),
        "hypotheses": hypotheses[:5],
        "references": references[:5],
    }
    print(f"[Translation] BLEU = {result['bleu']}")
    return result


def evaluate_summarization(model, tokenizer, val_data: list, n_samples: int = 100) -> dict:
    print(f"[Eval] Summarization ROUGE on {n_samples} samples ...")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    r1, r2, rL = [], [], []
    hyps, refs = [], []

    for ex in val_data[:n_samples]:
        prompt = format_summarization(ex["article"])
        pred = generate_output(model, tokenizer, prompt, max_new_tokens=150)
        ref = ex["summary"]
        scores = scorer.score(ref, pred)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        rL.append(scores["rougeL"].fmeasure)
        hyps.append(pred)
        refs.append(ref)

    result = {
        "rouge1": round(sum(r1) / len(r1) * 100, 2),
        "rouge2": round(sum(r2) / len(r2) * 100, 2),
        "rougeL": round(sum(rL) / len(rL) * 100, 2),
        "hypotheses": hyps[:5],
        "references": refs[:5],
    }
    print(f"[Summarization] ROUGE-1={result['rouge1']}, ROUGE-2={result['rouge2']}, ROUGE-L={result['rougeL']}")
    return result


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", s).strip()


def token_f1(pred: str, ref: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    ref_tokens  = normalize_answer(ref).split()
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0
    p = num_common / len(pred_tokens)
    r = num_common / len(ref_tokens)
    return 2 * p * r / (p + r)


def evaluate_qa(model, tokenizer, val_data: list, n_samples: int = 100) -> dict:
    print(f"[Eval] QA EM+F1 on {n_samples} samples ...")
    em_scores, f1_scores = [], []
    hyps, refs = [], []

    for ex in val_data[:n_samples]:
        prompt = format_qa(ex["context"], ex["question"])
        pred = generate_output(model, tokenizer, prompt, max_new_tokens=64)
        ref = ex["answer"]
        em_scores.append(float(normalize_answer(pred) == normalize_answer(ref)))
        f1_scores.append(token_f1(pred, ref))
        hyps.append(pred)
        refs.append(ref)

    result = {
        "exact_match": round(sum(em_scores) / len(em_scores) * 100, 2),
        "f1": round(sum(f1_scores) / len(f1_scores) * 100, 2),
        "hypotheses": hyps[:5],
        "references": refs[:5],
    }
    print(f"[QA] EM={result['exact_match']}, F1={result['f1']}")
    return result


def build_results_table(results: dict) -> pd.DataFrame:
    rows = [{"Model": k, **v} for k, v in results.items()
            if not any(isinstance(v2, list) for v2 in v.values())]
    return pd.DataFrame(rows)
