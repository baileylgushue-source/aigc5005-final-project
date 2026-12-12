"""Run the Gradio demo with a versioned PII detector."""

import os
import sys
from functools import partial
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pii_detector.registry import load_model


def load_detector():
    config = ROOT / os.getenv("PII_CONFIG", "configs/base.yaml")
    if not config.is_file():
        raise FileNotFoundError("Configuration file missing. Check PII_CONFIG.")
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    registry = ROOT / settings["paths"]["registry"]
    return load_model(registry)


def check_text(text, *, model):
    if not isinstance(text, str) or not text.strip():
        return "Enter some text before running the check."
    if len(text) > 10000:
        return "Please check one section of up to 10,000 characters at a time."

    # The saved classifier applies its validation-selected threshold.
    if model.predict([text])[0] == 1:
        return "Possible personal information detected. Review the text before sharing."
    return "No personal information flagged. Check for missed details before sharing."


def build_app(model):
    import gradio as gr

    return gr.Interface(
        fn=partial(check_text, model=model),
        inputs=gr.Textbox(
            label="Text to review",
            lines=6,
            placeholder="Enter a fictional example here…",
        ),
        outputs=gr.Textbox(label="Review result", interactive=False),
        title="Personal information checker",
        description=(
            "Use fictional examples only. The model flags the entire passage "
            "for human review. It can miss details or raise false alarms."
        ),
        submit_btn="Check text",
        flagging_mode="never",
        analytics_enabled=False,
    )


if __name__ == "__main__":
    try:
        detector = load_detector()
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        raise SystemExit(f"PII checker could not start. {error}") from error
    print(f"Loaded PII model {os.environ['PII_MODEL_VERSION']}")
    build_app(detector).launch(share=False)
