import argparse
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from datasets import load_dataset

DEFAULT_DATASET = "HuggingFaceH4/orca_dpo_pairs_no_system_prompt"
DEFAULT_COLUMNS = {
    "prompt": "prompt",
    "chosen": "chosen",
    "rejected": "rejected",
}


def first_available_column(row: Mapping, names: Iterable[str]) -> str:
    for name in names:
        if name in row:
            return name
    raise KeyError(
        f"Could not find any of the expected columns {list(names)}. "
        f"Available columns: {list(row)}"
    )


def extract_text(value, *, preferred_role: str = "assistant") -> str:
    """Normalize a string or chat-message list into a clean plain string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        # First try matching the expected role (e.g. "assistant" or "user")
        for msg in reversed(value):
            if isinstance(msg, Mapping) and msg.get("role") == preferred_role:
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
        # Fallback: last non-empty message content
        for msg in reversed(value):
            if isinstance(msg, Mapping):
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
            elif isinstance(msg, str) and msg.strip():
                return msg.strip()
    return str(value).strip()


def download_dpo_dataset(
    dataset: str,
    *,
    config: str | None = None,
    split: str = "train",
    limit: int | None = 1000,
    prompt_column: str | None = None,
    chosen_column: str | None = None,
    rejected_column: str | None = None,
):
    download_args = [dataset]
    if config:
        download_args.append(config)

    try:
        ds = load_dataset(*download_args, split=split)
    except ValueError as error:
        if split == "train" and 'Unknown split "train"' in str(error):
            ds = load_dataset(*download_args, split="train_prefs")
        else:
            raise
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    if len(ds) == 0:
        raise ValueError(f"Dataset split '{split}' is empty")

    first_row = ds[0]
    prompt_name = prompt_column or first_available_column(
        first_row, ("prompt", "instruction", "question")
    )
    chosen_name = chosen_column or first_available_column(
        first_row, ("chosen", "winning_response", "preferred")
    )
    rejected_name = rejected_column or first_available_column(
        first_row, ("rejected", "losing_response", "dispreferred")
    )

    rows = []
    skipped = 0
    for row in ds:
        instruction = extract_text(row[prompt_name], preferred_role="user")
        chosen = extract_text(row[chosen_name], preferred_role="assistant")
        rejected = extract_text(row[rejected_name], preferred_role="assistant")

        if not instruction or not chosen or not rejected or chosen == rejected:
            skipped += 1
            continue

        rows.append(
            {
                "instruction": instruction,
                "input": "",
                "chosen": chosen,
                "rejected": rejected,
            }
        )

    if skipped:
        print(f"Skipped {skipped} empty or identical preference pairs")
    return rows


def save_json(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2, ensure_ascii=False)
        file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face preference dataset for DPO training."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"Hugging Face dataset ID (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional dataset configuration/subset name",
    )
    parser.add_argument(
        "--split", default="train", help="Dataset split (default: train)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Maximum number of rows to download; use 0 for all rows",
    )
    parser.add_argument("--prompt-column", default=None)
    parser.add_argument("--chosen-column", default=None)
    parser.add_argument("--rejected-column", default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "dpo_data.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be at least 0")

    rows = download_dpo_dataset(
        args.dataset,
        config=args.config,
        split=args.split,
        limit=None if args.limit == 0 else args.limit,
        prompt_column=args.prompt_column,
        chosen_column=args.chosen_column,
        rejected_column=args.rejected_column,
    )
    save_json(rows, args.output)
    print(f"Saved {len(rows)} preference pairs to {args.output}")


if __name__ == "__main__":
    main()