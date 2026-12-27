"""Generate expected.json: DeepSeek's own encoding of each request in cases.json.

The reference is DeepSeek's encoding/encoding.py from the DeepSeek-V4.1-Flash-1214 model repository
(https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214, encoding/encoding.py), which renders a conversation
(encode_messages) and tokenizes it with template control tokens kept apart from message text (tokenize_prompt).
core/tests/official_encoding.rs checks that dsx's server encoding gives the same text and token ids.

    uv run --with tokenizers python -I gen.py ENCODING_PY TOKENIZER_JSON cases.json expected.json

ENCODING_PY and TOKENIZER_JSON are the 1214 repository's encoding/encoding.py and tokenizer.json. The test uses the
bundled tests/data/tokenizer-v41.json.gz, which differs from the 1214 tokenizer only in the spelling of id 129264
(the image token), so text-only cases give the same ids.
"""

import copy
import hashlib
import importlib.util
import json
import sys
from types import SimpleNamespace

from tokenizers import Tokenizer


# chat_template.jinja (DeepSeek-V4.1-Flash-1214), line 27
EFFORT_MAP = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}


def main() -> None:
    enc_path, tok_path, cases_path, out_path = sys.argv[1:5]
    spec = importlib.util.spec_from_file_location("deepseek_encoding", enc_path)
    enc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enc)
    tok = SimpleNamespace(backend_tokenizer=Tokenizer.from_file(tok_path))

    out = []
    for case in json.load(open(cases_path, encoding="utf-8")):
        req = case["request"]
        messages = copy.deepcopy(req["messages"])
        if req.get("tools"):
            # as the 1214 chat_template.jinja does: "Top-level tools attach to a leading system message, or to a new
            # empty one."
            if messages and messages[0].get("role") == "system":
                messages[0]["tools"] = req["tools"]
            else:
                messages.insert(0, {"role": "system", "content": "", "tools": req["tools"]})
        # chat_template.jinja: effort "none" means chat mode when the request sets no thinking switch, and the
        # OpenAI effort names map to budgets through its effort_map
        effort = req.get("reasoning_effort")
        if "thinking" in req:
            thinking = req["thinking"].get("type") != "disabled"
        else:
            thinking = effort != "none"
        prompt = enc.encode_messages(
            messages,
            thinking_mode="thinking" if thinking else "chat",
            reasoning_effort=EFFORT_MAP.get(effort, effort) if isinstance(effort, str) else effort,
        )
        out.append({"name": case["name"], "text": str(prompt), "ids": enc.tokenize_prompt(prompt, tok)})

    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    doc = {
        "source": "deepseek-ai/DeepSeek-V4.1-Flash-1214 encoding/encoding.py + tokenizer.json",
        "encoding_py_sha256": sha(enc_path),
        "tokenizer_json_sha256": sha(tok_path),
        "cases": out,
    }
    json.dump(doc, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(out)} cases -> {out_path}")


if __name__ == "__main__":
    main()
