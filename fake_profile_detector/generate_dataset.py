"""
Dataset Generator for Fake Instagram Profile Detection
Generates a realistic synthetic dataset mimicking Kaggle's fake Instagram dataset
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_dataset(n_samples=2000):
    n_real = n_samples // 2
    n_fake = n_samples // 2

    # ─── REAL ACCOUNTS ───────────────────────────────────────────────
    real = {
        "profile pic":        np.ones(n_real, dtype=int),
        "nums/length username": np.random.uniform(0, 0.2, n_real).round(4),
        "fullname words":     np.random.randint(1, 4, n_real),
        "nums/length fullname": np.random.uniform(0, 0.1, n_real).round(4),
        "name==username":     np.random.choice([0, 1], n_real, p=[0.85, 0.15]),
        "description length": np.random.randint(20, 150, n_real),
        "external URL":       np.random.choice([0, 1], n_real, p=[0.6, 0.4]),
        "private":            np.random.choice([0, 1], n_real, p=[0.5, 0.5]),
        "#posts":             np.random.randint(10, 500, n_real),
        "#followers":         np.random.randint(50, 5000, n_real),
        "#follows":           np.random.randint(50, 1000, n_real),
        "fake":               np.zeros(n_real, dtype=int),
    }

    # ─── FAKE / BOT ACCOUNTS ─────────────────────────────────────────
    fake = {
        "profile pic":        np.random.choice([0, 1], n_fake, p=[0.6, 0.4]),
        "nums/length username": np.random.uniform(0.3, 1.0, n_fake).round(4),
        "fullname words":     np.random.randint(0, 2, n_fake),
        "nums/length fullname": np.random.uniform(0.2, 1.0, n_fake).round(4),
        "name==username":     np.random.choice([0, 1], n_fake, p=[0.4, 0.6]),
        "description length": np.random.randint(0, 30, n_fake),
        "external URL":       np.random.choice([0, 1], n_fake, p=[0.8, 0.2]),
        "private":            np.random.choice([0, 1], n_fake, p=[0.9, 0.1]),
        "#posts":             np.random.randint(0, 20, n_fake),
        "#followers":         np.random.randint(0, 200, n_fake),
        "#follows":           np.random.randint(500, 7500, n_fake),
        "fake":               np.ones(n_fake, dtype=int),
    }

    df = pd.concat([pd.DataFrame(real), pd.DataFrame(fake)], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/instagram_fake_accounts.csv", index=False)
    print(f"✅ Dataset saved → data/instagram_fake_accounts.csv  ({len(df)} rows)")
    return df

if __name__ == "__main__":
    df = generate_dataset()
    print(df.head())
    print("\nClass distribution:")
    print(df["fake"].value_counts())
