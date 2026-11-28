"""Convert the DeepSpeed ZeRO shards of a training checkpoint into float32 weights.

Usage: python scripts/consolidate_weights.py <checkpoint-dir> <output>

<output> must not exist yet. Depending on the DeepSpeed version it is written as a single file or as a
folder of shards; copy config.json and the tokenizer files of the checkpoint next to the converted
weights to load them. The step is optional: checkpoint-<step>/ folders already hold loadable 16-bit weights.
"""
import os
import sys

from deepspeed.utils.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict


def consolidate(ckpt_dir, output_file):
    if os.path.exists(output_file):
        sys.exit(f"{output_file} already exists; choose a new output path.")
    print(f"Consolidating shards from {ckpt_dir} -> {output_file}...")
    convert_zero_checkpoint_to_fp32_state_dict(ckpt_dir, output_file)
    print("Done!")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python scripts/consolidate_weights.py <checkpoint-dir> <output>")
        sys.exit(1)
    consolidate(sys.argv[1], sys.argv[2])
