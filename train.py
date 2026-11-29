"""Train and compare two T5 models with identical data and model configuration."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer, set_seed

from prepare_data import write_json


DEFAULT_MODEL = "google/t5-efficient-tiny"
MODEL_REVISION = "3441d7e"
PROMPT = "answer briefly: {question}"
GENERATION = {"max_new_tokens": 160, "num_beams": 2, "do_sample": False}


def read_split(data_dir, name):
    rows = json.loads((data_dir / f"{name}.json").read_text(encoding="utf-8"))
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Expected a non-empty split without duplicate IDs: {name}")
    return rows


def build_loader(rows, tokenizer, args, shuffle=False):
    def collate(items):
        inputs = tokenizer(
            [PROMPT.format(question=row["question"]) for row in items],
            max_length=args.max_input_tokens, truncation=True, padding=True, return_tensors="pt",
        )
        targets = tokenizer(
            text_target=[row["answer"] for row in items], padding=True, return_tensors="pt",
        )
        if targets["input_ids"].shape[1] > args.max_target_tokens:
            raise ValueError("Answer exceeds max target tokens. Review it or increase --max-target-tokens.")
        labels = targets["input_ids"].masked_fill(targets["attention_mask"] == 0, -100)
        return {**inputs, "labels": labels}

    generator = torch.Generator().manual_seed(args.seed)
    return DataLoader(rows, batch_size=args.batch_size, shuffle=shuffle,
                      generator=generator, collate_fn=collate)


def run_epoch(model, batches, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for batch in batches:
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            loss = model(**batch).loss
            batch_loss = loss.detach().item()
            if not math.isfinite(batch_loss):
                raise ValueError("Loss is non-finite. Check the learning rate and inputs.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            tokens = batch["labels"].ne(-100).sum().item()
            total_loss += batch_loss * tokens
            total_tokens += tokens
    return total_loss / total_tokens


def train_one(system, config, tokenizer, train_rows, val_rows, args, device, model_source, model_options):
    set_seed(args.seed)
    if system == "M1":
        model = AutoModelForSeq2SeqLM.from_config(config)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_source, config=config, **model_options)
    model.to(device)
    learning_rate = args.lr_m1 if system == "M1" else args.lr_m2
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    train_batches = build_loader(train_rows, tokenizer, args, shuffle=True)
    val_batches = build_loader(val_rows, tokenizer, args)
    checkpoint = args.output / f"{system}_best_checkpoint"
    history, best_epoch, best_loss = [], None, float("inf")
    started = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_batches, device, optimizer)
        val_loss = run_epoch(model, val_batches, device)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)
        print(json.dumps({"system": system, **row}), flush=True)
        if val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            write_json(checkpoint / "qa_generation.json", {
                "question_prompt": PROMPT,
                "question_context_prompt": PROMPT + "\ncontext: {context}",
                "max_input_tokens_baseline": args.max_input_tokens,
                "generation_kwargs": GENERATION,
            })

    model_settings = {
        "source": args.model,
        "source_revision": MODEL_REVISION if args.model == DEFAULT_MODEL else None,
        "initialization": "random" if system == "M1" else "pretrained",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "encoder_layers": config.num_layers,
        "decoder_layers": config.num_decoder_layers,
        "hidden_size": config.d_model,
        "feed_forward_size": config.d_ff,
        "attention_heads": config.num_heads,
        "loss": "Teacher-forced token cross-entropy; padding labels ignored (-100)",
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "learning_rate": learning_rate,
        "gradient_clip_norm": 1.0,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "optimizer_steps": len(train_batches) * args.epochs,
        "checkpoint_selection": "Lowest validation token loss; earlier checkpoint wins ties",
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "train_samples": len(train_rows),
        "validation_samples": len(val_rows),
        "seed": args.seed,
        "device": str(device),
        "pytorch": torch.__version__,
        "max_input_tokens": args.max_input_tokens,
        "max_target_tokens": args.max_target_tokens,
        "seconds": round(time.monotonic() - started, 2),
        "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        if device.type == "cuda" else None,
    }
    write_json(args.output / f"{system}_training.json", model_settings)
    write_json(args.output / f"{system}_loss.json", history)
    return {"checkpoint": checkpoint, "history": history, "best_epoch": best_epoch}


def export_predictions(result, test_rows, output, args, device):
    checkpoint = result["checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(device).eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(test_rows), args.batch_size):
            rows = test_rows[start:start + args.batch_size]
            tokens = tokenizer([PROMPT.format(question=row["question"]) for row in rows],
                               max_length=args.max_input_tokens, truncation=True,
                               padding=True, return_tensors="pt").to(device)
            generated = model.generate(**tokens, **GENERATION)
            for row, prediction in zip(rows, tokenizer.batch_decode(generated, skip_special_tokens=True)):
                predictions.append({"id": row["id"], "prediction": prediction.strip()})
    write_json(output, predictions)


def plot_histories(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), squeeze=False, figsize=(5.4 * len(results), 3.8))
    for ax, (system, result) in zip(axes.flat, results.items()):
        history = result["history"]
        epochs = [row["epoch"] for row in history]
        ax.plot(epochs, [row["train_loss"] for row in history], marker=".", label="Training")
        ax.plot(epochs, [row["val_loss"] for row in history], marker=".", label="Validation")
        ax.axvline(result["best_epoch"], color="#64748b", linestyle="--", label="Selected checkpoint")
        ax.set(title=system, xlabel="Epoch", ylabel="Cross-entropy per token")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-dir", type=Path, help="Use an existing local copy of --model.")
    parser.add_argument("--cache-dir", type=Path, default=Path(".model-cache"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr-m1", type=float, default=0.0005)
    parser.add_argument("--lr-m2", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-input-tokens", type=int, default=192)
    parser.add_argument("--max-target-tokens", type=int, default=224)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-val", type=int)
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()
    sizes = [args.epochs, args.batch_size, args.max_input_tokens, args.max_target_tokens]
    sizes.extend(limit for limit in (args.limit_train, args.limit_val) if limit is not None)
    if min(sizes) < 1 or min(args.lr_m1, args.lr_m2) <= 0:
        parser.error("Epochs, batch size, token limits, smoke limits and learning rates must be positive.")
    if (args.limit_train is not None or args.limit_val is not None) and not args.skip_test:
        parser.error("Use --skip-test with smoke-run sample limits.")

    train_rows = read_split(args.data, "train")[:args.limit_train]
    val_rows = read_split(args.data, "val")[:args.limit_val]
    train_ids = {row["id"] for row in train_rows}
    val_ids = {row["id"] for row in val_rows}
    if train_ids & val_ids:
        raise ValueError("Train and validation IDs overlap.")

    use_cuda = torch.cuda.is_available()
    if args.device == "cuda" and not use_cuda:
        parser.error("CUDA is unavailable in this PyTorch environment.")
    device = torch.device(("cuda" if use_cuda else "cpu") if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model_options = {"cache_dir": args.cache_dir}
    model_source = args.model_dir if args.model_dir is not None else args.model
    if args.model_dir is not None and not (args.model_dir / "config.json").is_file():
        parser.error("--model-dir must contain a downloaded model and config.json.")
    if args.model_dir is None and args.model == DEFAULT_MODEL:
        model_options["revision"] = MODEL_REVISION
    config = AutoConfig.from_pretrained(model_source, **model_options)
    if not config.is_encoder_decoder:
        parser.error("The two systems require an encoder–decoder architecture.")
    tokenizer = AutoTokenizer.from_pretrained(model_source, **model_options)
    args.output.mkdir(parents=True, exist_ok=False)

    results = {}
    for system in ("M1", "M2"):
        results[system] = train_one(system, config, tokenizer, train_rows, val_rows, args, device,
                                    model_source, model_options)
    plot_histories(results, args.output / "training_validation_loss.png")
    if not args.skip_test:
        test_rows = read_split(args.data, "test")
        if {row["id"] for row in test_rows} & (train_ids | val_ids):
            raise ValueError("Test IDs overlap with train or validation IDs.")
        for system, result in results.items():
            export_predictions(result, test_rows, args.output / f"{system}_predictions.json", args, device)


if __name__ == "__main__":
    main()
