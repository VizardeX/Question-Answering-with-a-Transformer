import argparse, os, json, inspect
from pathlib import Path
from typing import Dict, List
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer, AutoModelForQuestionAnswering,
    TrainingArguments, Trainer, default_data_collator, __version__ as HF_VERSION
)

# ---------- Paths / defaults ----------
def get_defaults():
    ROOT = Path(__file__).resolve().parents[1]
    DATA = ROOT / "data" / "squad"
    MODELS = ROOT / "models"
    return {
        "train_file": str(DATA / "train-v1.1.json"),
        "validation_file": str(DATA / "dev-v1.1.json"),
        "output_dir": str(MODELS / "distilbert-squad"),
    }

def get_args():
    d = get_defaults()
    p = argparse.ArgumentParser()
    p.add_argument("--train_file", type=str, default=d["train_file"])
    p.add_argument("--validation_file", type=str, default=d["validation_file"])
    p.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    p.add_argument("--output_dir", type=str, default=d["output_dir"])
    p.add_argument("--max_length", type=int, default=384)
    p.add_argument("--doc_stride", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)  # will convert to steps if needed
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

# ---------- Flatten SQuAD v1.1 ----------
def load_and_flatten_squad(json_path: str) -> Dict[str, List]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)["data"]
    out = {"id": [], "context": [], "question": [], "answers": []}
    for article in data:
        for para in article.get("paragraphs", []):
            context = para["context"]
            for qa in para.get("qas", []):
                texts = [a["text"] for a in qa.get("answers", [])] or [""]
                starts = [a["answer_start"] for a in qa.get("answers", [])] or [0]
                out["id"].append(qa["id"])
                out["context"].append(context)
                out["question"].append(qa["question"])
                out["answers"].append({"text": texts, "answer_start": starts})
    return out

def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[Info] Using transformers {HF_VERSION}")

    # Build DatasetDict from local JSON
    train_dict = load_and_flatten_squad(args.train_file)
    val_dict = load_and_flatten_squad(args.validation_file)
    raw = DatasetDict({
        "train": Dataset.from_dict(train_dict),
        "validation": Dataset.from_dict(val_dict)
    })

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    pad_on_right = tokenizer.padding_side == "right"

    def prepare_train_features(examples):
        tokenized = tokenizer(
            examples["question" if pad_on_right else "context"],
            examples["context" if pad_on_right else "question"],
            truncation="only_second" if pad_on_right else "only_first",
            max_length=args.max_length,
            stride=args.doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )
        sample_mapping = tokenized.pop("overflow_to_sample_mapping")
        offset_mapping = tokenized.pop("offset_mapping")
        start_positions, end_positions = [], []

        for i, offsets in enumerate(offset_mapping):
            input_ids = tokenized["input_ids"][i]
            cls_index = input_ids.index(tokenizer.cls_token_id)
            seq_ids = tokenized.sequence_ids(i)
            sample_index = sample_mapping[i]
            answers = examples["answers"][sample_index]

            if len(answers["text"]) == 0:
                start_positions.append(cls_index)
                end_positions.append(cls_index)
            else:
                start_char = answers["answer_start"][0]
                end_char = start_char + len(answers["text"][0])

                token_start_index = 0
                while seq_ids[token_start_index] != (1 if pad_on_right else 0):
                    token_start_index += 1
                token_end_index = len(input_ids) - 1
                while seq_ids[token_end_index] != (1 if pad_on_right else 0):
                    token_end_index -= 1

                if not (offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char):
                    start_positions.append(cls_index)
                    end_positions.append(cls_index)
                else:
                    while token_start_index < len(offsets) and offsets[token_start_index][0] <= start_char:
                        token_start_index += 1
                    start_positions.append(token_start_index - 1)
                    while offsets[token_end_index][1] >= end_char:
                        token_end_index -= 1
                    end_positions.append(token_end_index + 1)

        tokenized["start_positions"] = start_positions
        tokenized["end_positions"] = end_positions
        return tokenized

    def prepare_validation_features(examples):
        tokenized = tokenizer(
            examples["question" if pad_on_right else "context"],
            examples["context" if pad_on_right else "question"],
            truncation="only_second" if pad_on_right else "only_first",
            max_length=args.max_length,
            stride=args.doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )
        sample_mapping = tokenized.pop("overflow_to_sample_mapping")
        tokenized["example_id"] = []

        for i in range(len(tokenized["input_ids"])):
            seq_ids = tokenized.sequence_ids(i)
            context_index = 1 if pad_on_right else 0
            tokenized["offset_mapping"][i] = [
                (o if seq_ids[k] == context_index else None)
                for k, o in enumerate(tokenized["offset_mapping"][i])
            ]
            sample_index = sample_mapping[i]
            tokenized["example_id"].append(examples["id"][sample_index])
        return tokenized

    train_dataset = raw["train"].map(
        prepare_train_features, batched=True, remove_columns=raw["train"].column_names
    )
    eval_dataset = raw["validation"].map(
        prepare_validation_features, batched=True, remove_columns=raw["validation"].column_names
    )

    model = AutoModelForQuestionAnswering.from_pretrained(args.model_name)

    # -------- Version-agnostic TrainingArguments --------
    sig = inspect.signature(TrainingArguments.__init__)
    allowed = set(sig.parameters.keys())

    ta_kwargs = dict(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        logging_steps=200,
        seed=args.seed,
    )

    # Newer versions support these:
    if "warmup_ratio" in allowed:
        ta_kwargs["warmup_ratio"] = args.warmup_ratio
    elif "warmup_steps" in allowed:
        # heuristic: 10% warmup; set steps later based on length if needed
        ta_kwargs["warmup_steps"] = 0

    if "evaluation_strategy" in allowed:
        ta_kwargs["evaluation_strategy"] = "epoch"
    elif "evaluate_during_training" in allowed:
        ta_kwargs["evaluate_during_training"] = True  # very old versions

    if "save_strategy" in allowed:
        ta_kwargs["save_strategy"] = "epoch"
    elif "save_steps" in allowed:
        ta_kwargs["save_steps"] = 2000

    if "fp16" in allowed:
        ta_kwargs["fp16"] = False

    training_args = TrainingArguments(**ta_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Training complete. Model saved to:", args.output_dir)

if __name__ == "__main__":
    main()
