import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class MetricsLogger(object):

    def __init__(self, name, keys=None, config=None, path=None):
        self.name = name
        self.pointer = 0
        self.records = {}
        self.key_order = list(keys or [])

        for key in self.key_order:
            self.records[key] = []

        if config is not None and path is not None:
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, "config.pkl"), "wb") as handle:
                pickle.dump(config, handle)

    def _ensure_key(self, key):
        if key not in self.records:
            self.records[key] = [np.nan] * self.pointer
            self.key_order.append(key)

    def add(self, **kwargs):
        for key in kwargs:
            self._ensure_key(key)

        for key in self.key_order:
            self.records[key].append(kwargs.get(key, np.nan))

        self.pointer += 1

    def to_dataframe(self):
        return pd.DataFrame({key: self.records[key] for key in self.key_order})

    def save(self, path, file_stem):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, f"{file_stem}.pkl"), "wb") as handle:
            pickle.dump(self, handle)

        df = self.to_dataframe()
        csv_path = os.path.join(path, f"{file_stem}.csv")
        df.to_csv(csv_path, index=False)
        print(f"Saved CSV to {csv_path}")
        return csv_path

    def save_curve(self, path, file_name, x_key, y_key, title, ylabel, rolling_window=None):
        if x_key not in self.records or y_key not in self.records:
            return None

        df = self.to_dataframe()
        plot_df = df[[x_key, y_key]].dropna()
        if plot_df.empty:
            return None

        plt.figure(figsize=(8, 5))
        plt.plot(plot_df[x_key], plot_df[y_key], linewidth=1.6, alpha=0.7, label=ylabel)

        if rolling_window is not None and len(plot_df) >= rolling_window:
            rolling = plot_df[y_key].rolling(window=rolling_window, min_periods=1).mean()
            plt.plot(plot_df[x_key], rolling, linewidth=2.4, label=f"{ylabel} ({rolling_window}-pt avg)")
            plt.legend()

        plt.xlabel(x_key.replace("_", " ").title())
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        image_path = os.path.join(path, file_name)
        plt.savefig(image_path, dpi=160)
        plt.close()
        print(f"Saved plot to {image_path}")
        return image_path
