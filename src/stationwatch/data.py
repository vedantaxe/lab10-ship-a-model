"""Reproducible data splitting and training-data fingerprinting."""

import hashlib
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours
from stationwatch.config import Config


@dataclass(frozen=True)
class DataSplit:
    """Training, validation and untouched test partitions."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    fingerprint: str

    @property
    def X_train(self) -> pd.DataFrame:
        return self.train[FEATURES]

    @property
    def y_train(self) -> pd.Series:
        return self.train[TARGET]

    @property
    def X_validation(self) -> pd.DataFrame:
        return self.validation[FEATURES]

    @property
    def y_validation(self) -> pd.Series:
        return self.validation[TARGET]

    @property
    def X_test(self) -> pd.DataFrame:
        return self.test[FEATURES]

    @property
    def y_test(self) -> pd.Series:
        return self.test[TARGET]


def training_fingerprint(frame: pd.DataFrame) -> str:
    """Return a SHA-256 fingerprint of the training records."""
    ordered = frame.sort_index()

    payload = ordered.to_csv(
        index=True,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def load_data() -> pd.DataFrame:
    """Generate the original dataset using its unchanged defaults."""
    return make_station_hours()


def split_data(config: Config) -> DataSplit:
    """Create one reproducible stratified 60/20/20 split."""
    frame = load_data()

    development, test = train_test_split(
        frame,
        test_size=0.2,
        random_state=config.seed,
        stratify=frame[TARGET],
    )

    train, validation = train_test_split(
        development,
        test_size=0.25,
        random_state=config.seed,
        stratify=development[TARGET],
    )

    return DataSplit(
        train=train.sort_index().copy(),
        validation=validation.sort_index().copy(),
        test=test.sort_index().copy(),
        fingerprint=training_fingerprint(train),
    )


def resplit_development(
    original: DataSplit,
    config: Config,
) -> DataSplit:
    """Repeat development splitting without exposing test records."""
    development = pd.concat([original.train, original.validation]).sort_index()

    train, validation = train_test_split(
        development,
        test_size=0.25,
        random_state=config.seed,
        stratify=development[TARGET],
    )

    return DataSplit(
        train=train.sort_index().copy(),
        validation=validation.sort_index().copy(),
        test=original.test.copy(),
        fingerprint=training_fingerprint(train),
    )
