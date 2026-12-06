from pathlib import Path

import requests

file_name = "gpt2-small-124M.pth"
# file_name = "gpt2-medium-355M.pth"
# file_name = "gpt2-large-774M.pth"
# file_name = "gpt2-xl-1558M.pth"
url = f"https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/{file_name}"
weights_path = Path(__file__).resolve().parent / file_name

if not weights_path.exists():
    response = requests.get(url)
    with open(weights_path, "wb") as f:
        f.write(response.content)
    print(f"Downloaded to {weights_path}")
