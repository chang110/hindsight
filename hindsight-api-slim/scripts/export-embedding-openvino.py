#!/usr/bin/env python3
"""Export a Hugging Face embedding model to an OpenVINO IR for the ``openvino`` provider.

``OpenVINOEmbeddings`` pools and normalizes itself, so the IR exported here keeps the bare
``last_hidden_state``: inputs ``input_ids`` / ``attention_mask`` of shape ``[1, max_tokens]``,
one output of shape ``[1, max_tokens, hidden]``.

The provider re-shapes the IR to every bucket it compiles (128/512 by default), so export
once with ``--max-tokens`` set to the longest bucket you plan to use.

Usage::

    uv run --with openvino --with torch --with transformers \
        python scripts/export-embedding-openvino.py \
        --model BAAI/bge-large-zh-v1.5 --output /models/bge-large-zh-v1.5-openvino

Then:

    HINDSIGHT_API_EMBEDDINGS_PROVIDER=openvino
    HINDSIGHT_API_EMBEDDINGS_OPENVINO_MODEL_PATH=/models/bge-large-zh-v1.5-openvino/model.xml
    # the tokenizer defaults to the model.xml directory this script writes it to
"""

import argparse
import sys
from pathlib import Path


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export an embedding model to OpenVINO IR.")
    parser.add_argument("--model", required=True, help="Hugging Face model id or local directory")
    parser.add_argument("--output", required=True, help="Output directory for model.xml/model.bin and the tokenizer")
    parser.add_argument("--max-tokens", type=int, default=512, help="Fixed sequence length of the IR (default: 512)")
    parser.add_argument(
        "--fp16", action="store_true", help="Compress IR weights to fp16 (smaller; may be slower on NPU)"
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing model.xml")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    out = Path(args.output)
    xml = out / "model.xml"
    if xml.exists() and not args.overwrite:
        print(f"{xml} already exists; pass --overwrite to replace it", file=sys.stderr)
        return 2
    try:
        import openvino as ov
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised only without the extra installed
        print(f"missing dependency: {exc}; install openvino, torch and transformers", file=sys.stderr)
        return 2

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        attn_implementation="eager",
    ).eval()

    class LastHiddenState(torch.nn.Module):
        def __init__(self, inner: "torch.nn.Module") -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: "torch.Tensor", attention_mask: "torch.Tensor") -> "torch.Tensor":
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    encoded = tokenizer(
        "warmup",
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=args.max_tokens,
    )
    example = {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
    wrapper = LastHiddenState(model).eval()
    with torch.no_grad():
        ov_model = ov.convert_model(wrapper, example_input=example)

    names = [inp.get_any_name() for inp in ov_model.inputs]
    if names != ["input_ids", "attention_mask"]:
        print(f"unexpected IR input names {names}; expected input_ids/attention_mask", file=sys.stderr)
        return 1
    ov_model.reshape({"input_ids": [1, args.max_tokens], "attention_mask": [1, args.max_tokens]})

    out.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, str(xml), compress_to_fp16=args.fp16)
    tokenizer.save_pretrained(str(out))

    print(f"wrote {xml}")
    print(f"  inputs:  {[(i.get_any_name(), list(i.partial_shape)) for i in ov_model.inputs]}")
    print(f"  outputs: {[(o.get_any_name(), list(o.partial_shape)) for o in ov_model.outputs]}")
    print("")
    print("Point the server at it:")
    print("  HINDSIGHT_API_EMBEDDINGS_PROVIDER=openvino")
    print(f"  HINDSIGHT_API_EMBEDDINGS_OPENVINO_MODEL_PATH={xml}")
    print(f"  # HINDSIGHT_API_EMBEDDINGS_OPENVINO_TOKENIZER_NAME_OR_PATH={out} (default)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
