#!/usr/bin/env python3
"""Generate simple text datasets for 2D DBSCAN."""

from pathlib import Path
import random


DATASET_SIZES = (50_000, 100_000, 500_000, 1_000_000, 10_000_000)
CLUSTERS = (
    (-12.0, -12.0),
    (-4.0, -12.0),
    (4.0, -12.0),
    (12.0, -12.0),
    (-12.0, 12.0),
    (-4.0, 12.0),
    (4.0, 12.0),
    (12.0, 12.0),
)


def main():
    output_dir = Path(__file__).resolve().parent
    rng_seed = 4442

    for num_points in DATASET_SIZES:
        rng = random.Random(rng_seed)
        path = output_dir / f"points_{num_points}.txt"
        with path.open("w", encoding="ascii", buffering=1024 * 1024) as dataset:
            for _ in range(num_points):
                if rng.random() < 0.05:
                    x = rng.uniform(-16.0, 16.0)
                    y = rng.uniform(-16.0, 16.0)
                else:
                    center_x, center_y = rng.choice(CLUSTERS)
                    x = rng.gauss(center_x, 0.75)
                    y = rng.gauss(center_y, 0.75)
                dataset.write(f"{x:.5f} {y:.5f}\n")

        print(f"Wrote {num_points:,} points to {path}")


if __name__ == "__main__":
    main()
