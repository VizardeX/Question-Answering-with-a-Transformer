import argparse, json
from pathlib import Path
from typing import Dict, List
from datasets import Dataset
from transformers import pipeline
import evaluate
from tqdm import tqdm

def get_defaults():
    ROOT = Path(__file__).resolve().parents[1]
    return {
        "validation_file": str(ROOT / "data" / "squad" / "dev-v1.1.json"),
        "model_path": str(ROOT / "models" / "distilbert-squad"),
    }

def get_args():
    d = get_defaults()
    p = argparse.ArgumentParser()
    p.add_argument("--validation_file", type=str, default=d["validation_file"])
    p.add_argument("--model_path", type=str, default=d["model_path"])
    p.add_argument("--subset", type=int, default=1000, help="Use -1 for full dev")
    return p.parse_args()

def load_and_flatten_squad(json_path: str) -> Dict[str, List]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)["data"]
    out = {"id": [], "context": [], "question": [], "answers": []}
    for article in data:
        for para in article.get("paragraphs", []):
            context = para["context"]
            for qa in para.get("qas", []):
                ans_texts = [a["text"] for a in qa.get("answers", [])] or [""]
                ans_starts = [a["answer_start"] for a in qa.get("answers", [])] or [0]
                out["id"].append(qa["id"])
                out["context"].append(context)
                out["question"].append(qa["question"])
                out["answers"].append({"text": ans_texts, "answer_start": ans_starts})
    return out

def main():
    args = get_args()
    val_dict = load_and_flatten_squad(args.validation_file)
    val = Dataset.from_dict(val_dict)
    if args.subset > 0:
        val = val.select(range(min(args.subset, len(val))))

    qa_pipe = pipeline("question-answering", model=args.model_path, tokenizer=args.model_path)

    preds = []
    refs = {"id": [], "answers": []}
    for ex in tqdm(val):
        out = qa_pipe(question=ex["question"], context=ex["context"])
        preds.append({"id": ex["id"], "prediction_text": out["answer"]})
        refs["id"].append(ex["id"])
        refs["answers"].append(ex["answers"])

    metric = evaluate.load("squad")
    score = metric.compute(predictions=preds, references=refs)
    print(score)

if __name__ == "__main__":
    main()
