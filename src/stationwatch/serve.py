"""Serve registered StationWatch models through a Gradio interface."""

import math
import os

import gradio as gr
import pandas as pd

from bike_data import FEATURES
from stationwatch.registry import ModelRegistry, RegistryError


class InputValidationError(ValueError):
    """Raised when station input values are invalid."""


WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def validate_number(
    name,
    value,
    minimum,
    maximum,
    integer=False,
):
    """Validate a required numeric station input."""
    if value is None or value == "":
        raise InputValidationError(f"{name} is required.")

    if isinstance(value, bool):
        raise InputValidationError(f"{name} must be numeric.")

    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(f"{name} must be numeric.") from exc

    if not math.isfinite(number):
        raise InputValidationError(f"{name} must be finite.")

    if not minimum <= number <= maximum:
        raise InputValidationError(f"{name} must be between {minimum} and {maximum}.")

    if integer:
        if not number.is_integer():
            raise InputValidationError(f"{name} must be a whole number.")

        return int(number)

    return number


def validate_inputs(
    hour,
    weekday,
    temp_c,
    rain_mm,
    capacity,
    bikes_now,
    event_nearby,
    minutes_since_restock,
):
    """Validate inputs and return one model-ready row."""
    hour = validate_number("Hour", hour, 5, 22, integer=True)

    if isinstance(weekday, str) and weekday in WEEKDAYS:
        weekday = WEEKDAYS.index(weekday)

    weekday = validate_number("Weekday", weekday, 0, 6, integer=True)

    temp_c = validate_number("Temperature", temp_c, -30, 60)

    rain_mm = validate_number("Rainfall", rain_mm, 0, 5)

    capacity = validate_number(
        "Station capacity",
        capacity,
        15,
        35,
        integer=True,
    )

    bikes_now = validate_number(
        "Available bikes",
        bikes_now,
        0,
        capacity,
        integer=True,
    )

    if isinstance(event_nearby, bool):
        event_nearby = int(event_nearby)

    event_nearby = validate_number(
        "Nearby event",
        event_nearby,
        0,
        1,
        integer=True,
    )

    minutes_since_restock = validate_number(
        "Minutes since restock",
        minutes_since_restock,
        0,
        719,
        integer=True,
    )

    values = {
        "hour": hour,
        "weekday": weekday,
        "temp_c": temp_c,
        "rain_mm": rain_mm,
        "capacity": capacity,
        "bikes_now": bikes_now,
        "event_nearby": event_nearby,
        "minutes_since_restock": minutes_since_restock,
    }

    return pd.DataFrame(
        [values],
        columns=FEATURES,
    )


class StationWatchPredictor:
    """Load one trusted registered model and make predictions."""

    def __init__(
        self,
        model_root=None,
        model_version=None,
    ):
        self.model_root = (
            model_root
            if model_root is not None
            else os.environ.get(
                "MODEL_ROOT",
                "registry",
            )
        )

        requested_version = (
            model_version
            if model_version is not None
            else os.environ.get(
                "MODEL_VERSION",
                "latest",
            )
        )

        registry = ModelRegistry(self.model_root)

        self.model, self.metadata = registry.load(requested_version)

        self.version = self.metadata["version"]

        self.threshold = float(self.metadata["settings"]["warning_threshold"])

    def predict(
        self,
        hour,
        weekday,
        temp_c,
        rain_mm,
        capacity,
        bikes_now,
        event_nearby,
        minutes_since_restock,
    ):
        """Return the probability and operational warning."""
        row = validate_inputs(
            hour,
            weekday,
            temp_c,
            rain_mm,
            capacity,
            bikes_now,
            event_nearby,
            minutes_since_restock,
        )

        probability = float(self.model.predict_proba(row)[0, 1])

        if probability >= self.threshold:
            warning = (
                "WARNING: Elevated empty-station risk. "
                "Review station conditions and consider "
                "redistribution."
            )
        else:
            warning = "Below warning threshold. Continue monitoring station conditions."

        return probability, warning


def create_app(predictor):
    """Build the Gradio application."""

    def predict_for_ui(*values):
        try:
            probability, warning = predictor.predict(*values)
        except InputValidationError as exc:
            raise gr.Error(str(exc)) from exc

        return probability, warning

    with gr.Blocks(
        title="StationWatch",
    ) as app:
        gr.Markdown(
            "# StationWatch\n"
            "### Lakeshore Bike Share\n"
            "Predict the probability that a station "
            "will run out of bicycles during the next hour."
        )

        gr.Markdown(
            f"**Model version:** `{predictor.version}`  \n"
            f"**Model type:** "
            f"{predictor.metadata['model_type']}  \n"
            f"**Warning threshold:** "
            f"{predictor.threshold:.2f}"
        )

        with gr.Row():
            with gr.Column():
                hour = gr.Slider(
                    minimum=5,
                    maximum=22,
                    step=1,
                    value=17,
                    label="Hour of day",
                )

                weekday = gr.Dropdown(
                    choices=WEEKDAYS,
                    value="Monday",
                    label="Day of week",
                )

                temp_c = gr.Number(
                    value=22,
                    label="Temperature (Celsius)",
                )

                rain_mm = gr.Number(
                    value=0,
                    label="Rainfall (mm)",
                )

            with gr.Column():
                capacity = gr.Number(
                    value=23,
                    label="Station capacity",
                )

                bikes_now = gr.Number(
                    value=3,
                    label="Available bicycles",
                )

                event_nearby = gr.Checkbox(
                    value=False,
                    label="Event nearby",
                )

                minutes_since_restock = gr.Number(
                    value=180,
                    label="Minutes since last restock",
                )

        predict_button = gr.Button(
            "Predict empty-station risk",
            variant="primary",
        )

        probability = gr.Number(
            label="Empty-station probability (0 to 1)",
            interactive=False,
        )

        warning = gr.Textbox(
            label="Operational recommendation",
            interactive=False,
        )

        predict_button.click(
            fn=predict_for_ui,
            inputs=[
                hour,
                weekday,
                temp_c,
                rain_mm,
                capacity,
                bikes_now,
                event_nearby,
                minutes_since_restock,
            ],
            outputs=[
                probability,
                warning,
            ],
            api_name="predict",
        )

        gr.Markdown(
            "**Limitations:** This model was trained on "
            "synthetic data. Probability calibration and "
            "real-world performance have not been established. "
            "Predictions support human decisions and do not "
            "guarantee bicycle availability."
        )

    return app


def main():
    """Load the configured model and start the local server."""
    try:
        predictor = StationWatchPredictor()
    except RegistryError as exc:
        raise SystemExit(f"StationWatch startup error: {exc}") from exc

    print(
        f"StationWatch loaded model {predictor.version} from {predictor.model_root}",
        flush=True,
    )

    app = create_app(predictor)

    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )


if __name__ == "__main__":
    main()
