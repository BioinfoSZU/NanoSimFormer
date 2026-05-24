import sys
import os
import re
import random
import numpy as np
import pandas as pd
import pysam
import argparse
import math
import logging
from tqdm import tqdm
import pod5
from remora import io, refine_signal_map

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

logging.getLogger("Remora").disabled = True

BASE_TO_INT = {"A": 1, "C": 2, "G": 3, "T": 4, "U": 4}


def encode_sequence(seq: str) -> np.ndarray:
    return np.array([BASE_TO_INT.get(b, 0) for b in seq], dtype=np.int8)


def mean_qscore_of_qstring(qstring: str) -> float:
    """Calculates mean Q-score from a Q-string (official code)"""
    qstr = qstring[60:] if len(qstring) > 60 else qstring
    # Convert ASCII to phred quality scores, then to estimated error
    errors = [10**(-(ord(char) - 33)/10) for char in qstr]
    # Calculate mean error
    mean_error = sum(errors) / len(errors)
    # Convert back to q-score
    mean_qscore = -10 * math.log10(mean_error)
    return mean_qscore


def get_read_stats(cigar_splitted, strand):
    match, mismatch, insertion, deletion, n_clips = [], [], [], [], [0, 0]
    for index in range(0, len(cigar_splitted) - 1, 2):  # items[-1] is actually ""
        count, symbol = int(cigar_splitted[index]), cigar_splitted[index + 1]
        if symbol == "=":
            match.append(int(count))
        elif symbol == "X":
            mismatch.append(int(count))
        elif symbol == "I":
            insertion.append(int(count))
        elif symbol == "D":
            deletion.append(int(count))
        elif symbol == "S":
            if strand == "+":
                if index == 0:
                    n_clips[0] += count
                else:
                    n_clips[1] += count
            if strand == "-":
                if index == 0:
                    n_clips[1] += count
                else:
                    n_clips[0] += count
    return match, mismatch, insertion, deletion, n_clips


def parse_samfile(samfile, outfile):
    supp_cnt, unmap_cnt, split_cnt = 0, 0, 0
    out_f = open(outfile, 'w')
    print(
        "read_id\tchr\tstrand\tref_start\tmapq\tquality_score\tmatch\tmismatch\tinsertion\tdeletion\tleft_clip\tright_clip\tread_len\taligned_read_len\talign_ratio\tidentity\tmismatch_error\tinsertion_error\tdeletion_error",
        end="\n", file=out_f
    )

    sf = pysam.AlignmentFile(samfile)
    for read in tqdm(sf.fetch(), desc='Input bam pre-processing...'):
        if read.is_unmapped:
            unmap_cnt += 1
            continue
        if read.is_supplementary:
            supp_cnt += 1
            continue
        if read.query_sequence is None:
            print("FAIL:", read.qname, read.reference_name)
            continue
        if read.has_tag("pi"):
            """
            pi:Z: parent read id for a split read
            """
            split_cnt += 1
            continue

        rid = read.query_name
        flag = read.flag
        start = read.reference_start + 1
        mapq = read.mapping_quality
        cigar = read.cigarstring
        seq = read.query_sequence
        chromo = read.reference_name
        qscore = read.query_qualities
        qscore_str = read.query_qualities_str

        if read.has_tag('qs'):
            qs = read.get_tag('qs')
        else:
            qs = mean_qscore_of_qstring(qscore_str)

        strand = '-' if int(flag) & 0x10 else '+'

        cigar_splitted = re.split('([^0-9])', cigar.strip())
        match, mismatch, insertion, deletion, n_clips = get_read_stats(cigar_splitted, strand=strand)

        match, mismatch, insertion, deletion = np.sum(match), np.sum(mismatch), np.sum(insertion), np.sum(deletion)
        align_ratio = 1 - (n_clips[0] + n_clips[1]) / len(seq)
        aligned_read_length = match + mismatch + insertion

        l = match + mismatch + insertion + deletion
        mismatch_err = mismatch / l
        insertion_err = insertion / l
        deletion_err = deletion / l
        identity = match / l

        print(
            str(rid) + "\t" +
            str(chromo) + "\t" +
            str(strand) + "\t" +
            str(int(start)) + "\t" +
            str(int(mapq)) + "\t" +
            str(float(qs)) + "\t" +
            str(int(match)) + "\t" +
            str(int(mismatch)) + "\t" +
            str(int(insertion)) + "\t" +
            str(int(deletion)) + "\t" +
            str(int(n_clips[0])) + "\t" +
            str(int(n_clips[1])) + "\t" +
            str(int(len(seq))) + "\t" +
            str(int(aligned_read_length)) + "\t" +
            str(float(align_ratio)) + "\t" +
            str(float(identity)) + "\t" +
            str(float(mismatch_err)) + "\t" +
            str(float(insertion_err)) + "\t" +
            str(float(deletion_err)),
            end="\n",
            file=out_f,
        )

    print(f"supplementary alignments: {supp_cnt}", end="\n", )
    print(f"unmapped alignments: {unmap_cnt}", end="\n", )
    print(f"split reads: {split_cnt}", end="\n", )
    out_f.close()


_pod5_dr = None
_bam_fh = None
_sig_map_refiner = None


def extract_chunks_from_read(args_tuple):
    (
        rid, chemistry, pa_shift, pa_scale,
        signal_chunk_len, max_chunk_seq_len, min_chunk_seq_len,
        min_dwell_time, max_dwell_time,
    ) = args_tuple

    try:
        reverse_signal = chemistry == "rna004"

        pod5_read = _pod5_dr.get_read(str(rid))
        bam_read = None
        for bam_read in _bam_fh.get_alignments(rid):
            if bam_read is not None:
                break
        if bam_read is None:
            return []

        io_read = io.Read.from_pod5_and_alignment(
            pod5_read,
            bam_read,
            reverse_signal=reverse_signal,
        )

        io_read.set_refine_signal_mapping(_sig_map_refiner, ref_mapping=True)

        curr_strand = io_read.ref_reg.strand

        region = io_read.extract_ref_reg(io_read.ref_reg.adjust(), signal_type="pa")

        region_seq = region.seq
        region_sig = region.norm_signal
        region_sig = (region_sig - pa_shift) / pa_scale
        seq2sig_map = region.seq_to_sig_map

        if curr_strand == "-":
            region_seq = region_seq[::-1]
            region_sig = region_sig[::-1]
            max_signal_len = seq2sig_map[-1]
            seq2sig_map = max_signal_len - seq2sig_map
            seq2sig_map = seq2sig_map[::-1]

        all_dwells = np.diff(seq2sig_map).astype(np.int32)
        total_sig_len = len(region_sig)
        n_bases = len(region_seq)

        cum_dwells = np.cumsum(all_dwells)

        full_seq_encoded = encode_sequence(region_seq)

        region_sig = region_sig.astype(np.float32)

        is_rna = (chemistry == "rna004")

        chunks = []
        seq_start = 0
        while seq_start < n_bases:
            sig_start = int(seq2sig_map[seq_start])

            if sig_start + signal_chunk_len > total_sig_len:
                break

            offset = int(cum_dwells[seq_start - 1]) if seq_start > 0 else 0
            target = offset + signal_chunk_len

            idx = int(np.searchsorted(cum_dwells, target, side='left'))

            if idx >= n_bases:
                break

            seq_end = idx + 1  # include the base at position idx
            chunk_seq_len = seq_end - seq_start

            if chunk_seq_len < min_chunk_seq_len:
                seq_start += max(1, chunk_seq_len)
                continue

            if chunk_seq_len > max_chunk_seq_len:
                seq_start += max(1, chunk_seq_len)
                continue

            chunk_dwells = all_dwells[seq_start:seq_end].copy()
            if np.any(chunk_dwells < min_dwell_time) or np.any(chunk_dwells > max_dwell_time):
                seq_start += max(1, chunk_seq_len)
                continue

            dwell_sum = int(chunk_dwells.sum())
            excess = dwell_sum - signal_chunk_len  # excess >= 0

            if excess > 0:
                chunk_dwells[-1] -= excess
                if chunk_dwells[-1] < min_dwell_time:
                    seq_start += max(1, chunk_seq_len)
                    continue

            chunk_signal = region_sig[sig_start : sig_start + signal_chunk_len]
            chunk_seq_encoded = full_seq_encoded[seq_start:seq_end].copy()

            if is_rna:
                chunk_signal = chunk_signal[::-1].copy()
                chunk_seq_encoded = chunk_seq_encoded[::-1].copy()
                chunk_dwells = chunk_dwells[::-1].copy()

            chunks.append((
                chunk_signal,
                chunk_seq_encoded,
                chunk_seq_len,
                chunk_dwells,
            ))

            seq_start = seq_end

        return chunks

    except Exception as e:
        logger.warning(f"Failed to process read {rid}: {e}")
        return []


def main(args):
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    stat_df_file = os.path.join(output_dir, "read_stats.tsv")
    if not os.path.exists(stat_df_file):
        logger.info("Parsing BAM file to compute read statistics...")
        parse_samfile(args.bam, stat_df_file)
    else:
        logger.info(f"Read statistics file already exists: {stat_df_file}")

    stat_df = pd.read_csv(stat_df_file, sep="\t", header=0)
    logger.info(f"Total reads in BAM statistics: {len(stat_df)}")

    conditions = (
        (stat_df['identity'] >= args.min_identity) &
        (stat_df['quality_score'] >= args.min_quality) &
        (stat_df['align_ratio'] >= args.min_align_ratio) &
        (stat_df['aligned_read_len'] >= args.min_aligned_read_len) &
        (stat_df['mapq'] >= args.min_mapq)
    )
    if args.chrom_ids is not None:
        conditions = conditions & (stat_df['chr'].isin(args.chrom_ids))

    filter_read_ids = stat_df[conditions]['read_id'].tolist()
    logger.info(f"Reads passing quality filters: {len(filter_read_ids)}")

    if args.max_reads is not None and len(filter_read_ids) > args.max_reads:
        random.seed(args.seed)
        filter_read_ids = random.sample(filter_read_ids, args.max_reads)
        logger.info(f"Subsampled to {args.max_reads} reads (seed={args.seed})")

    if len(filter_read_ids) == 0:
        logger.error("No reads passed the quality filters. Check your filter thresholds.")
        sys.exit(1)

    pa_shift = args.pa_shift
    pa_scale = args.pa_scale
    if pa_shift is None or pa_scale is None:
        if args.chemistry == "dna_r1041":
            pa_shift = 93.69239463939118
            pa_scale = 23.506745239082388
        elif args.chemistry == "rna004":
            pa_shift = 80.8758975922949
            pa_scale = 17.26975967138176
        else:
            raise ValueError(
                f"Unknown chemistry '{args.chemistry}'. "
                "Provide --pa_shift and --pa_scale explicitly, "
                "or use one of: dna_r1041, rna004."
            )

    CHEMISTRY_DEFAULTS = {
        "dna_r1041": {"sample_rate": 5000, "seq_speed": 400},
        "rna004":    {"sample_rate": 4000, "seq_speed": 130},
    }

    chem_params = CHEMISTRY_DEFAULTS[args.chemistry]
    signal_chunk_len = args.signal_chunk_len
    if signal_chunk_len is None:
        signal_chunk_len = chem_params["sample_rate"]  # 1 second of signal
        logger.info(f"Auto-selected signal_chunk_len={signal_chunk_len} for {args.chemistry} "
                    f"(1 s × {chem_params['sample_rate']} Hz)")
    expected_bases = int(signal_chunk_len * chem_params["seq_speed"] / chem_params["sample_rate"])

    min_chunk_seq_len = args.min_chunk_seq_len
    if min_chunk_seq_len is None:
        min_chunk_seq_len = int(0.75 * expected_bases)
        logger.info(f"Auto-selected min_chunk_seq_len={min_chunk_seq_len} "
                    f"(0.75 × {expected_bases} expected bases)")

    max_chunk_seq_len = args.max_chunk_seq_len
    if max_chunk_seq_len is None:
        max_chunk_seq_len = int(1.25 * expected_bases)
        logger.info(f"Auto-selected max_chunk_seq_len={max_chunk_seq_len} "
                    f"(1.25 × {expected_bases} expected bases)")

    logger.info(
        f"Dataset parameters: chemistry={args.chemistry}, "
        f"signal_chunk_len={signal_chunk_len}, "
        f"min_chunk_seq_len={min_chunk_seq_len}, "
        f"max_chunk_seq_len={max_chunk_seq_len}, "
        f"min_dwell={args.min_dwell}, max_dwell={args.max_dwell}, "
        f"pa_shift={pa_shift}, pa_scale={pa_scale}"
    )

    logger.info(f"Extracting chunks from {len(filter_read_ids)} reads...")

    global _pod5_dr, _bam_fh, _sig_map_refiner
    _pod5_dr = pod5.DatasetReader(args.pod5)
    _bam_fh = io.ReadIndexedBam(args.bam, skip_non_primary=True)
    _sig_map_refiner = refine_signal_map.SigMapRefiner(
        kmer_model_filename=args.kmer_model,
        do_rough_rescale=True,
        scale_iters=0,
        do_fix_guage=True,
    )

    worker_args = [
        (
            rid,
            args.chemistry,
            pa_shift,
            pa_scale,
            signal_chunk_len,
            max_chunk_seq_len,
            min_chunk_seq_len,
            args.min_dwell,
            args.max_dwell,
        )
        for rid in filter_read_ids
    ]

    all_chunks = []
    for args_tuple in tqdm(worker_args, desc="Extracting chunks"):
        result = extract_chunks_from_read(args_tuple)
        if result:
            all_chunks.extend(result)

    logger.info(f"Total chunks extracted: {len(all_chunks)}")

    if len(all_chunks) == 0:
        logger.error("No chunks were extracted. Check your data and parameters.")
        sys.exit(1)

    if args.max_chunks is not None and len(all_chunks) > args.max_chunks:
        random.seed(args.seed)
        all_chunks = random.sample(all_chunks, args.max_chunks)
        logger.info(f"Subsampled to {args.max_chunks} chunks (seed={args.seed})")

    n_chunks = len(all_chunks)
    signals = np.zeros((n_chunks, signal_chunk_len), dtype=np.float32)
    sequences = np.zeros((n_chunks, max_chunk_seq_len), dtype=np.int8)
    sequence_lengths = np.zeros((n_chunks,), dtype=np.int32)
    dwells = np.zeros((n_chunks, max_chunk_seq_len), dtype=np.int32)

    for i, (sig, seq_enc, seq_len, dw) in enumerate(all_chunks):
        signals[i] = sig
        sequences[i, :seq_len] = seq_enc
        sequence_lengths[i] = seq_len
        dwells[i, :seq_len] = dw

    signal_path = os.path.join(output_dir, "signal.npy")
    sequence_path = os.path.join(output_dir, "sequence.npy")
    seqlen_path = os.path.join(output_dir, "sequence_length.npy")
    dwells_path = os.path.join(output_dir, "dwells.npy")

    np.save(signal_path, signals)
    np.save(sequence_path, sequences)
    np.save(seqlen_path, sequence_lengths)
    np.save(dwells_path, dwells)

    logger.info(f"Dataset saved to {output_dir}/")
    logger.info(f"  signal.npy           : shape={signals.shape}, dtype={signals.dtype}")
    logger.info(f"  sequence.npy         : shape={sequences.shape}, dtype={sequences.dtype}")
    logger.info(f"  sequence_length.npy  : shape={sequence_lengths.shape}, dtype={sequence_lengths.dtype}")
    logger.info(f"  dwells.npy           : shape={dwells.shape}, dtype={dwells.dtype}")
    logger.info("Done.")


def cli_main():
    parser = argparse.ArgumentParser(
        prog="python -m nano_signal_simulator create_dataset",
        description="Create NanoSimFormer training dataset from aligned BAM and POD5 files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    required = parser.add_argument_group("Required arguments")
    required.add_argument(
        "--bam", type=str, required=True,
        help="Path to the aligned BAM file (must be indexed with 'samtools index').",
    )
    required.add_argument(
        "--pod5", type=str, required=True,
        help="Path to the POD5 file or directory containing POD5 files.",
    )
    required.add_argument(
        "--kmer_model", type=str, required=True,
        help="Path to the official k-mer level table for signal refinement "
             "(e.g., 'dna_r10.4.1_e8.2_400bps/9mer_levels_v1.txt').",
    )
    required.add_argument(
        "--output", type=str, required=True,
        help="Output directory for the generated .npy dataset files.",
    )

    chem = parser.add_argument_group("Chemistry and normalization")
    chem.add_argument(
        "--chemistry", type=str, default="dna_r1041", required=True,
        choices=["dna_r1041", "rna004"],
        help="Sequencing chemistry. Determines default signal chunk length, "
             "PA normalization values, and read orientation.",
    )
    chem.add_argument(
        "--pa_shift", type=float, default=None,
        help="Picoampere shift for z-normalization. "
             "If not provided, uses chemistry default (DNA R10.4.1: 93.69239463939118, RNA004: 80.8758975922949).",
    )
    chem.add_argument(
        "--pa_scale", type=float, default=None,
        help="Picoampere scale for z-normalization. "
             "If not provided, uses chemistry default (DNA R10.4.1: 23.506745239082388, RNA004: 17.26975967138176).",
    )

    filt = parser.add_argument_group("Read quality filters")
    filt.add_argument(
        "--min_identity", type=float, default=0.99,
        help="Minimum alignment identity to include a read.",
    )
    filt.add_argument(
        "--min_quality", type=float, default=20.0,
        help="Minimum mean Q-score to include a read.",
    )
    filt.add_argument(
        "--min_align_ratio", type=float, default=0.995,
        help="Minimum alignment ratio (1 - clipped_fraction).",
    )
    filt.add_argument(
        "--min_aligned_read_len", type=int, default=1000,
        help="Minimum aligned read length (bases).",
    )
    filt.add_argument(
        "--min_mapq", type=int, default=1,
        help="Minimum mapping quality (MAPQ).",
    )
    filt.add_argument(
        "--chrom_ids", type=str, nargs="+", default=None,
        help="Restrict to specific chromosome IDs (e.g., chr1 chr2). "
             "If not specified, all chromosomes are used.",
    )

    chunk = parser.add_argument_group("Chunk extraction")
    chunk.add_argument(
        "--signal_chunk_len", type=int, default=None,
        help="Fixed signal chunk length in samples. "
             "Default: 5000 for DNA R10.4.1 (5 kHz), 4000 for RNA004 (4 kHz).",
    )
    chunk.add_argument(
        "--max_chunk_seq_len", type=int, default=None,
        help="Maximum number of bases per chunk. "
             "Default: auto-computed as int(1.25 × expected_bases). "
             "DNA R10.4.1: 500, RNA004: 162.",
    )
    chunk.add_argument(
        "--min_chunk_seq_len", type=int, default=None,
        help="Minimum number of bases per chunk. "
             "Default: auto-computed as int(0.75 × expected_bases). "
             "DNA R10.4.1: 300, RNA004: 97.",
    )
    chunk.add_argument(
        "--min_dwell", type=int, default=4,
        help="Minimum per-base dwell time (signal samples).",
    )
    chunk.add_argument(
        "--max_dwell", type=int, default=256,
        help="Maximum per-base dwell time (signal samples).",
    )
    chunk.add_argument(
        "--max_chunks", type=int, default=None,
        help="Maximum number of chunks to keep (randomly subsampled). "
             "If not specified, all extracted chunks are saved.",
    )
    chunk.add_argument(
        "--max_reads", type=int, default=None,
        help="Maximum number of reads to process (randomly subsampled after filtering). "
             "Useful for quick previews or debugging. If not specified, all filtered reads are used.",
    )

    exe = parser.add_argument_group("Execution")
    exe.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible subsampling.",
    )

    args = parser.parse_args()
    main(args)


if __name__ == "__main__":
    cli_main()

