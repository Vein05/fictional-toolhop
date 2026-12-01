"""Read the downloaded ToolHop.json and write it as JSON lines. Run as ``python3 -I extract_raw.py RAW OUT``.

Run in isolated mode so that nothing next to the downloaded data can be
imported. Only the standard library is used. Prints the sha256 of the raw file.
"""

import hashlib
import json
import sys


def main() -> None:
    raw, out = sys.argv[1], sys.argv[2]
    data = open(raw, "rb").read()
    digest = hashlib.sha256(data).hexdigest()
    examples = json.loads(data.decode("utf-8"))
    if not isinstance(examples, list):
        raise SystemExit("ToolHop.json is not a list")
    keys = ("id", "question", "answer", "sub_task", "tools", "functions", "domain", "answer_type",
            "previous_answer_type")
    with open(out, "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps({k: e.get(k) for k in keys}, ensure_ascii=False) + "\n")
    print(json.dumps({"sha256": digest, "n": len(examples)}))


if __name__ == "__main__":
    main()
