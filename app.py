"""Local adaptation of the original Colab Gradio interface."""
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import pandas as pd
from experiment import TRAIN, TEST, NUM, TEXT, RULES, LIMIT, fit, predict, read


def analyze(model, frame):
    state, level, scores = predict(model, frame)
    s, confidence = state[0], scores[0]
    action, when = RULES[s]
    return (s.upper(), f"{level[0]}/5", f"{confidence:.2f}",
            "Below 0.40" if confidence < LIMIT else "At or above 0.40",
            action.replace("_", " ").capitalize(), when.replace("_", " ").capitalize())


def build(model, inputs=None):
    def submit(text, duration, sleep, energy, stress, ambience):
        if not text or not text.strip():
            raise gr.Error("Enter a reflection first.")
        frame = pd.DataFrame([[text.strip(), duration, sleep, energy, stress, ambience]],
                             columns=[TEXT, *NUM, "ambience_type"])
        return analyze(model, frame)

    def sample(row):
        index = int(row) - 1
        if inputs is None or not 0 <= index < len(inputs):
            raise gr.Error("Select an available input position.")
        return analyze(model, inputs.iloc[[index]])

    with gr.Blocks(title="Emotional Intelligence & Decision Engine") as demo:
        gr.Markdown("# Emotional Intelligence & Decision Engine\n"
                    "Varsha S Rao · Individual ArvyaX assessment · Local demo")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### User input")
                with gr.Tabs():
                    with gr.Tab("Reflection") as manual:
                        text = gr.Textbox(label="Reflection text", lines=3,
                                          placeholder="How was your session?")
                        ambience = gr.Dropdown(["ocean", "forest", "rain", "mountain", "cafe"],
                                               value="forest", label="Ambience (context only)")
                        with gr.Row():
                            duration = gr.Slider(1, 60, value=15, step=1, label="Duration (min)")
                            sleep = gr.Slider(0, 12, value=7, step=0.5, label="Sleep (hrs)")
                        with gr.Row():
                            energy = gr.Slider(1, 5, value=1, step=1, label="Energy (1–5)")
                            stress = gr.Slider(1, 5, value=1, step=1, label="Stress (1–5)")
                        run = gr.Button("Analyze Reflection", variant="primary")
                    if inputs is not None:
                        with gr.Tab("Workbook") as workbook:
                            gr.Markdown("Score one unlabeled input without displaying the journal "
                                        "entry or record ID. Positions follow workbook order.")
                            position = gr.Slider(1, len(inputs), value=1, step=1, label="Input position")
                            score = gr.Button("Score input", variant="primary")
            with gr.Column():
                gr.Markdown("### Model output")
                fields = []
                for name in ("Predicted emotional state", "Intensity level"):
                    fields.append(gr.Textbox(label=name, interactive=False))
                with gr.Row():
                    for name in ("Top state score", "Threshold status"):
                        fields.append(gr.Textbox(label=name, interactive=False))
                gr.Markdown("### Decision layer · fixed rules")
                with gr.Row():
                    for name in ("Suggested activity", "When"):
                        fields.append(gr.Textbox(label=name, interactive=False))
                gr.Markdown("A score is a forest vote share. It cannot establish how someone feels. "
                            "Activity suggestions are examples for this assessment.")
        gr.Markdown("The original model uses text, duration, sleep, energy and stress. "
                    "Ambience is displayed but excluded from the fitted features.")
        manual_inputs = [text, duration, sleep, energy, stress, ambience]
        run.click(submit, manual_inputs, fields, api_visibility="private")
        for field in manual_inputs:
            field.change(lambda: [""] * 6, None, fields, queue=False)
        if inputs is not None:
            score.click(sample, position, fields, api_visibility="private")
            position.change(lambda: [""] * 6, None, fields, queue=False)
            for tab in (manual, workbook):
                tab.select(lambda: [""] * 6, None, fields, queue=False)
        gr.ClearButton([text, *fields], value="Clear reflection and results")
    return demo


if __name__ == "__main__":
    training = read(TRAIN, True)
    app = build(fit(training), read(TEST) if TEST.exists() else None)
    app.launch(server_name="127.0.0.1", share=False, theme=gr.themes.Soft(),
               blocked_paths=[str(TRAIN.parent.resolve()), str(TRAIN.parent.parent.resolve() / "runs")])
