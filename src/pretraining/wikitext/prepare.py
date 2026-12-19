import argparse
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TextIO

DATA_DIR = Path(__file__).resolve().parent / "data"
SPLITS = ("train", "validation", "test")

HEADING = re.compile(
    r"(?P<opening>=(?:[ \t]+=)*)[ \t]+"
    r"(?P<title>.+?)[ \t]+"
    r"(?P<closing>=(?:[ \t]+=)*)[ \t]*(?P<ending>[.!?]?)"
)
SPACE_BEFORE_PUNCTUATION = re.compile(r"[ \t]+([,.;:!?])")


def clean_lines(lines: Iterable[str]) -> Iterator[str]:
    previous_blank = False
    for line in lines:
        if not line.strip():
            if not previous_blank:
                yield ""
            previous_blank = True
            continue

        previous_blank = False
        match = HEADING.fullmatch(line.strip())
        if match and match["opening"].count("=") == match["closing"].count("="):
            line = match["title"] + match["ending"]

        line = line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        yield SPACE_BEFORE_PUNCTUATION.sub(r"\1", line)


def clean_text(text: str) -> str:
    return "\n".join(clean_lines(text.split("\n")))


def source_lines(file: TextIO) -> Iterator[str]:
    ends_with_newline = True
    for line in file:
        ends_with_newline = line.endswith("\n")
        yield line[:-1] if ends_with_newline else line
    if ends_with_newline:
        yield ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean WikiText without changing the raw files.")
    parser.add_argument(
        "--dataset",
        choices=("wikitext-2", "wikitext-103"),
        default="wikitext-2",
    )
    args = parser.parse_args()
    source_dir = DATA_DIR / f"{args.dataset}-raw-v1"
    output_dir = DATA_DIR / f"{args.dataset}-clean-v1"

    for split in SPLITS:
        if not (source_dir / f"{split}.txt").is_file():
            raise FileNotFoundError(
                f"Missing WikiText split: {source_dir / f'{split}.txt'}"
            )
    output_dir.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        source = source_dir / f"{split}.txt"
        target = output_dir / f"{split}.txt"
        has_content = False
        with source.open(encoding="utf-8") as input_file, target.open(
            "x", encoding="utf-8"
        ) as output_file:
            for index, line in enumerate(clean_lines(source_lines(input_file))):
                if index:
                    output_file.write("\n")
                output_file.write(line)
                has_content = has_content or bool(line.strip())
        if not has_content:
            raise ValueError(f"Empty WikiText split: {source}")
        print(f"Saved {split} to {target}")


if __name__ == "__main__":
    main()
