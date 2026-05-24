import os
import random
import numpy as np
import re
import torch
import torch.nn.functional as F
import contextlib
import numpy.core.multiarray
from packaging import version
from pathlib import Path


MODEL_DIR = Path(__file__).parent / "models"
default_config_path = Path(__file__).parent / "config.toml"


def safe_globals():
    # Starting from version 2.4 PyTorch introduces a check for the objects loaded
    # with torch.load(weights_only=True). Starting from 2.6 weights_only=True becomes
    # a default and requires allowlisting of objects being loaded.
    # See: https://github.com/pytorch/pytorch/pull/137602
    # See: https://pytorch.org/docs/stable/notes/serialization.html#torch.serialization.add_safe_globals
    # See: https://github.com/huggingface/accelerate/pull/3036
    if version.parse(torch.__version__).release < version.parse("2.6").release:
        return contextlib.nullcontext()

    allowlist = [np.core.multiarray._reconstruct, np.core.multiarray.scalar, np.ndarray, np.dtype]  # np.core is allowed in numpy.__version__ < 2.0
    # numpy >1.25 defines numpy.dtypes.UInt32DType, but below works for
    # all versions of numpy
    allowlist += [bytes]
    allowlist += [type(np.dtype(np.int32))]
    allowlist += [type(np.dtype(np.uint32))]
    allowlist += [type(np.dtype(np.float32))]
    allowlist += [type(np.dtype(np.float64))]

    return torch.serialization.safe_globals(allowlist)


def get_canonical_seq(seq):
    seq = seq.upper()
    seq = re.sub(r"[^ATCG]", "N", seq)
    return seq


def N_to_ACTG(read):
    return "".join(random.choice("ACGT") if base == "N" else base for base in read)


def get_strand():
    return random.choice("+-")


def split_into_chunks(seq: torch.Tensor, chunk_length: int):
    N = seq.size(0)
    B = (N + chunk_length - 1) // chunk_length  # number of chunks

    pad_len = B * chunk_length - N
    padded = F.pad(seq, (0, pad_len), value=0)

    chunks = padded.view(B, chunk_length)

    seq_lengths = torch.full((B,), chunk_length, dtype=torch.long)
    seq_lengths[-1] = chunk_length - pad_len if pad_len > 0 else chunk_length

    return chunks, seq_lengths


def split_into_chunks_overlap(seq: torch.Tensor, chunk_length: int, overlap: int = 50):
    N = seq.size(0)

    if N <= chunk_length:
        pad_len = chunk_length - N
        padded = F.pad(seq, (0, pad_len), value=0)
        return padded.unsqueeze(0), torch.tensor([N], dtype=torch.long), 0

    stride = chunk_length - overlap
    stub = (N - overlap) % stride

    # Main chunks from seq[stub:] — divides evenly
    chunks = seq[stub:].unfold(0, chunk_length, stride)
    seq_lengths = torch.full((chunks.size(0),), chunk_length, dtype=torch.long)

    if stub > 0:
        first_chunk = seq[:chunk_length].unsqueeze(0)
        chunks = torch.cat([first_chunk, chunks], dim=0)
        seq_lengths = torch.cat([
            torch.tensor([chunk_length], dtype=torch.long),
            seq_lengths,
        ])

    return chunks, seq_lengths, stub


def exec_basecaller(output_directory, prefix, basecall_model, gpu, emit_bam):
    if isinstance(gpu, list):
        if len(gpu) == 1:
            device_str = f"{gpu[0]}"
        else:
            device_str = ",".join(map(str, gpu))
    else:
        device_str = f"{gpu}"

    basecall_out_path = os.path.join(output_directory, f"{prefix}.fastq" if not emit_bam else f"{prefix}.bam")
    basecall_lib_path = "/usr/local/lib/dorado"
    lib_env = ""
    if os.path.exists(basecall_lib_path):
        lib_env = f"LD_LIBRARY_PATH={basecall_lib_path}:$LD_LIBRARY_PATH"
    fastq_options = "--emit-fastq"
    if emit_bam:
        fastq_options = ""
    basecall_command = f"{lib_env} dorado basecaller --recursive {fastq_options} --device cuda:{device_str} {basecall_model} {output_directory}/{prefix}.pod5 > {basecall_out_path}"
    _ = os.system(basecall_command)
