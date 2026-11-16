# preprocess.py
from pathlib import Path
import argparse

import librosa
import numpy as np
import pandas as pd
import torch


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

SENSOR_COLUMNS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]

RAW_SKAB_DIR = Path("data/raw_data/skab")
OUTPUT_SKAB_DIR = Path("preprocessed/skab")

# MIMII audio preprocessing parameters.
# Chosen to match the project spec: 10-sec clip at 16 kHz with these
# parameters yields a log-mel spectrogram of shape (64, 313).
SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64

RAW_MIMII_DIR = Path("data/raw_data/mimii")
OUTPUT_MIMII_DIR = Path("preprocessed/mimii")


# -------------------------------------------------------------------
# SKAB preprocessing
# -------------------------------------------------------------------

def preprocess_skab_file(csv_path: Path, output_path: Path):
    """
    Convert one SKAB CSV file into a PyTorch .pt file.

    Output data shape:
        (n_sensors, n_timesteps)

    The saved dictionary contains:
        - data: sensor tensor
        - anomaly: anomaly labels, if available
        - changepoint: changepoint labels, if available
        - label_scope: "per_timestep"
        - sensor_names: list of sensor names
        - source_file: original CSV path
    """

    print(f"Processing: {csv_path}")

    # SKAB uses semicolon-separated CSV files.
    df = pd.read_csv(csv_path, sep=";")

    # Make sure all expected sensor columns are present.
    missing_sensors = [
        col for col in SENSOR_COLUMNS
        if col not in df.columns
    ]

    if missing_sensors:
        raise ValueError(
            f"Missing sensor columns in {csv_path}: "
            f"{missing_sensors}"
        )

    # Extract sensor measurements.
    #
    # pandas gives us:
    #     (timesteps, sensors)
    #
    # We transpose it because the model expects:
    #     (channels, length)
    sensor_data = df[SENSOR_COLUMNS].to_numpy()

    data = torch.tensor(
        sensor_data,
        dtype=torch.float32
    ).T

    # Optional ground-truth labels.
    anomaly = None
    changepoint = None

    if "anomaly" in df.columns:
        anomaly = torch.tensor(
            df["anomaly"].to_numpy(),
            dtype=torch.long
        )

    if "changepoint" in df.columns:
        changepoint = torch.tensor(
            df["changepoint"].to_numpy(),
            dtype=torch.long
        )

    # Store everything together.
    processed = {
        "data": data,
        "anomaly": anomaly,
        "changepoint": changepoint,
        "label_scope": "per_timestep",
        "sensor_names": SENSOR_COLUMNS,
        "source_file": str(csv_path),
    }

    # Create destination directory.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(processed, output_path)

    print(
        f"  Saved: {output_path} "
        f"| shape={tuple(data.shape)}"
    )


def preprocess_skab(
    raw_dir: Path = RAW_SKAB_DIR,
    output_dir: Path = OUTPUT_SKAB_DIR,
    overwrite: bool = False,
):
    """
    Preprocess every SKAB CSV file recursively.
    """

    csv_files = sorted(raw_dir.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}"
        )

    print(f"Found {len(csv_files)} SKAB CSV files.\n")

    processed_count = 0
    skipped_count = 0

    for csv_path in csv_files:

        # Preserve the directory structure.
        #
        # Example:
        # raw_data/skab/valve1/3.csv
        #
        # becomes:
        # preprocessed/skab/valve1/3.pt
        relative_path = csv_path.relative_to(raw_dir)
        output_path = (
            output_dir
            / relative_path.with_suffix(".pt")
        )

        if output_path.exists() and not overwrite:
            print(f"Skipping existing file: {output_path}")
            skipped_count += 1
            continue

        preprocess_skab_file(
            csv_path,
            output_path
        )

        processed_count += 1

    print("\n" + "=" * 60)
    print("SKAB preprocessing complete")
    print("=" * 60)
    print(f"Processed: {processed_count}")
    print(f"Skipped:   {skipped_count}")
    print(f"Output:    {output_dir}")


# -------------------------------------------------------------------
# MIMII preprocessing
# -------------------------------------------------------------------

def _infer_mimii_label(wav_path: Path) -> int:
    """
    MIMII organizes clips as:
        machine_type/id_XX/normal/*.wav
        machine_type/id_XX/abnormal/*.wav

    The label is encoded in the parent directory name.
    Returns 0 for normal, 1 for abnormal.
    """

    parent = wav_path.parent.name.lower()

    if parent == "normal":
        return 0

    if parent == "abnormal":
        return 1

    raise ValueError(
        f"Cannot infer normal/abnormal label from path: "
        f"{wav_path} (expected parent 'normal' or 'abnormal')"
    )


def preprocess_mimii_file(wav_path: Path, output_path: Path):
    """
    Convert one MIMII .wav clip into a PyTorch .pt file.

    Output data shape:
        (n_mels, n_frames)   # typically (64, 313)

    The saved dictionary contains:
        - data: log-mel spectrogram tensor
        - anomaly: per-clip label (0=normal, 1=abnormal) as a 0-d tensor
        - label_scope: "per_clip"  (SKAB uses "per_timestep")
        - machine_type: e.g. "fan", "pump", "slider", "valve"
        - machine_id: e.g. "id_00"
        - sample_rate / n_fft / hop_length / n_mels: extraction params
        - source_file: original wav path
    """

    print(f"Processing: {wav_path}")

    # Load audio at the target sample rate, mono.
    #
    # librosa.load returns a float32 numpy array of shape (n_samples,)
    # and will resample if the source rate differs (MIMII is already
    # 16 kHz, so this is effectively just a load).
    waveform, _ = librosa.load(
        wav_path,
        sr=SAMPLE_RATE,
        mono=True,
    )

    # Mel-scaled power spectrogram.
    #
    # Shape: (n_mels, n_frames)
    mel_power = librosa.feature.melspectrogram(
        y=waveform,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )

    # Convert to log scale (dB).
    #
    # ref=np.max normalizes the loudest bin per clip to 0 dB.
    # This per-clip normalization is standard for MIMII and keeps
    # the model from having to learn absolute gain differences.
    log_mel = librosa.power_to_db(
        mel_power,
        ref=np.max,
    )

    data = torch.tensor(
        log_mel,
        dtype=torch.float32,
    )

    # Per-clip anomaly label, stored as a 0-d long tensor.
    anomaly = torch.tensor(
        _infer_mimii_label(wav_path),
        dtype=torch.long,
    )

    # Recover machine_type and machine_id from the path.
    #
    # Expected structure:
    #     raw_data/mimii/<machine_type>/<machine_id>/<normal|abnormal>/clip.wav
    machine_type = wav_path.parents[2].name
    machine_id = wav_path.parents[1].name

    processed = {
        "data": data,
        "anomaly": anomaly,
        "label_scope": "per_clip",
        "machine_type": machine_type,
        "machine_id": machine_id,
        "sample_rate": SAMPLE_RATE,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "source_file": str(wav_path),
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(processed, output_path)

    print(
        f"  Saved: {output_path} "
        f"| shape={tuple(data.shape)} "
        f"| label={int(anomaly)}"
    )


def preprocess_mimii(
    raw_dir: Path = RAW_MIMII_DIR,
    output_dir: Path = OUTPUT_MIMII_DIR,
    overwrite: bool = False,
):
    """
    Preprocess every MIMII .wav clip recursively.
    """

    wav_files = sorted(raw_dir.rglob("*.wav"))

    if not wav_files:
        raise FileNotFoundError(
            f"No wav files found in {raw_dir}"
        )

    print(f"Found {len(wav_files)} MIMII wav files.\n")

    processed_count = 0
    skipped_count = 0

    for wav_path in wav_files:

        # Preserve the directory structure.
        #
        # Example:
        # raw_data/mimii/fan/id_00/normal/00000000.wav
        #
        # becomes:
        # preprocessed/mimii/fan/id_00/normal/00000000.pt
        relative_path = wav_path.relative_to(raw_dir)
        output_path = (
            output_dir
            / relative_path.with_suffix(".pt")
        )

        if output_path.exists() and not overwrite:
            print(f"Skipping existing file: {output_path}")
            skipped_count += 1
            continue

        preprocess_mimii_file(
            wav_path,
            output_path,
        )

        processed_count += 1

    print("\n" + "=" * 60)
    print("MIMII preprocessing complete")
    print("=" * 60)
    print(f"Processed: {processed_count}")
    print(f"Skipped:   {skipped_count}")
    print(f"Output:    {output_dir}")


# -------------------------------------------------------------------
# Command-line interface
# -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess SKAB and/or MIMII into PyTorch tensors."
    )

    parser.add_argument(
        "--dataset",
        choices=["skab", "mimii", "all"],
        default="all",
        help="Which dataset to preprocess (default: all).",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess files that already exist.",
    )

    args = parser.parse_args()

    if args.dataset in ("skab", "all"):
        preprocess_skab(overwrite=args.overwrite)

    if args.dataset in ("mimii", "all"):
        preprocess_mimii(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
