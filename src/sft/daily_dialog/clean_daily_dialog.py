import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATASET_DIR = Path(__file__).resolve().parent / "daily_dialog"
RAW_DIR = DATASET_DIR / "data"
CLEANED_DIR = DATASET_DIR / "cleaned"
SPLITS = ("test", "validation", "train")


def clean_turn(text: str) -> str:
    text = " ".join(text.split())
    text = re.sub(
        r"\b([A-Za-z]+)\s*(['’])\s*(s|re|ve|ll|d|m|t)\b",
        r"\1\2\3",
        text,
        flags=re.IGNORECASE,
    )

    def attach_punctuation(match: re.Match[str]) -> str:
        punctuation = match.group(1)
        # A spaced separator between numbers may be a decimal or a list.
        if (
            punctuation in {",", "."}
            and match.start() > 0
            and text[match.start() - 1].isdigit()
            and re.match(r"\s+\d", text[match.end() :])
        ):
            return match.group(0)
        return punctuation

    return re.sub(r"\s+([,.!?;:%])", attach_punctuation, text)


def main() -> None:
    if CLEANED_DIR.exists():
        raise FileExistsError(f"Cleaned dataset directory already exists: {CLEANED_DIR}")

    seen: dict[tuple[str, ...], str] = {}
    cleaned_splits: dict[str, list[dict]] = {}
    source_schema = None

    # Reserve test and validation conversations before selecting training data.
    for split in SPLITS:
        matches = list(RAW_DIR.glob(f"{split}-*.parquet"))
        if len(matches) != 1:
            raise ValueError(f"Expected one raw {split} file, found {len(matches)}")
        table = pq.read_table(matches[0])
        if source_schema is None:
            source_schema = table.schema.remove_metadata()
        elif not source_schema.equals(table.schema.remove_metadata()):
            raise ValueError(f"Unexpected schema in {matches[0]}")

        kept = []
        duplicates: Counter[str] = Counter()
        for row in table.to_pylist():
            dialog = [clean_turn(turn) for turn in row["dialog"]]
            if not dialog or any(not turn for turn in dialog):
                raise ValueError(f"Empty dialogue or turn in {split}")
            if len(dialog) != len(row["act"]) or len(dialog) != len(row["emotion"]):
                raise ValueError(f"Misaligned annotations in {split}")

            key = tuple(dialog)
            if key in seen:
                duplicates[seen[key]] += 1
                continue
            seen[key] = split
            row["dialog"] = dialog
            row["messages"] = [
                {"role": "user" if index % 2 == 0 else "assistant", "content": turn}
                for index, turn in enumerate(dialog)
            ]
            kept.append(row)

        cleaned_splits[split] = kept
        print(
            f"{split}: {table.num_rows:,} original, {len(kept):,} cleaned; "
            f"duplicates removed by first split: {dict(duplicates)}"
        )

    message_type = pa.list_(
        pa.struct([pa.field("role", pa.string()), pa.field("content", pa.string())])
    )
    schema = source_schema.append(pa.field("messages", message_type))
    CLEANED_DIR.mkdir()
    for split in SPLITS:
        output = CLEANED_DIR / f"{split}_dataset.parquet"
        pq.write_table(pa.Table.from_pylist(cleaned_splits[split], schema=schema), output)
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
