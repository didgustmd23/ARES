"""Summarize a recorded H1 gait CSV without changing a policy or environment."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    """Read the CSV path and the initial transient interval to exclude."""
    parser = argparse.ArgumentParser(description="Summarize an ARES H1 gait CSV log.")
    parser.add_argument("--input", type=Path, required=True, help="CSV created by record_h1_gait.py")
    parser.add_argument(
        "--skip_steps",
        type=int,
        default=200,
        help="Initial rows to exclude before calculating steady-state metrics.",
    )
    return parser.parse_args()


def load_numeric_columns(path: Path) -> dict[str, np.ndarray]:
    """Load every scalar numeric CSV column while preserving its original name."""
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"CSV header is missing: {path}")
        values = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name, raw_value in row.items():
                try:
                    values[name].append(float(raw_value))
                except (TypeError, ValueError):
                    values[name].append(np.nan)

    numeric = {
        name: np.asarray(column, dtype=np.float64)
        for name, column in values.items()
        if np.isfinite(column).any()
    }
    if not numeric:
        raise ValueError(f"No scalar numeric columns found: {path}")
    return numeric


def find_column(
    columns: dict[str, np.ndarray],
    required_words: tuple[str, ...],
    excluded_words: tuple[str, ...] = (),
) -> str | None:
    """Find the first column whose normalized name matches all requested words."""
    for name in columns:
        normalized = name.lower().replace("_", "")
        if all(word in normalized for word in required_words) and not any(
            word in normalized for word in excluded_words
        ):
            return name
    return None


def scalar_stats(values: np.ndarray) -> dict[str, float]:
    """Return compact statistics that remain valid when a column has missing rows."""
    finite = values[np.isfinite(values)]
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def main() -> None:
    """Print selected gait metrics and save the same result as JSON."""
    args = parse_args()
    columns = load_numeric_columns(args.input)
    row_count = len(next(iter(columns.values())))
    if args.skip_steps < 0 or args.skip_steps >= row_count:
        raise ValueError(f"--skip_steps must be between 0 and {row_count - 1}.")
    steady_columns = {name: values[args.skip_steps :] for name, values in columns.items()}

    summary: dict[str, object] = {
        "input": str(args.input.resolve()),
        "rows": row_count,
        "skip_steps": args.skip_steps,
        "analyzed_rows": row_count - args.skip_steps,
        "detected_columns": list(columns),
        "metrics": {},
    }
    metrics: dict[str, object] = summary["metrics"]  # type: ignore[assignment]

    # Base velocity names differ slightly between recorder revisions, so detect by words.
    vx_name = find_column(steady_columns, ("base", "lin", "vel", "x"))
    vy_name = find_column(steady_columns, ("base", "lin", "vel", "y"))
    yaw_name = find_column(steady_columns, ("base", "ang", "vel", "z"))
    for label, name in (("base_lin_vel_x", vx_name), ("base_lin_vel_y", vy_name), ("base_ang_vel_z", yaw_name)):
        if name is not None:
            metrics[label] = {"column": name, **scalar_stats(steady_columns[name])}

    command_x_name = find_column(steady_columns, ("command", "lin", "vel", "x"))
    if vx_name is not None and command_x_name is not None:
        error = np.abs(steady_columns[vx_name] - steady_columns[command_x_name])
        metrics["base_lin_vel_x_mae"] = float(np.nanmean(error))

    # Contact averages indicate stance asymmetry; a gap near zero is more balanced.
    left_contact_name = find_column(steady_columns, ("left", "contact"))
    right_contact_name = find_column(steady_columns, ("right", "contact"))
    if left_contact_name is not None and right_contact_name is not None:
        left_contact = steady_columns[left_contact_name] > 0.5
        right_contact = steady_columns[right_contact_name] > 0.5
        metrics["foot_contacts"] = {
            "left_column": left_contact_name,
            "right_column": right_contact_name,
            "left_ratio": float(np.mean(left_contact)),
            "right_ratio": float(np.mean(right_contact)),
            "ratio_gap": float(abs(np.mean(left_contact) - np.mean(right_contact))),
            "double_flight_ratio": float(np.mean(~left_contact & ~right_contact)),
        }

    # Report all knee scalar columns so the remaining awkward side can be identified.
    knee_columns = {
        name: scalar_stats(values)
        for name, values in steady_columns.items()
        if "knee" in name.lower()
    }
    if knee_columns:
        metrics["knee_columns"] = knee_columns

    output_path = args.input.with_name(f"{args.input.stem}_summary.json")
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Rows analyzed: {summary['analyzed_rows']} / {row_count} (skip {args.skip_steps})")
    for label, value in metrics.items():
        print(f"{label}: {value}")
    print(f"Summary: {output_path}")


if __name__ == "__main__":
    main()
