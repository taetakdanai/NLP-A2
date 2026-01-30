from flask import Flask, render_template, request
from model_infer import HPTextGenerator

app = Flask(__name__)

# Path assumes repo structure:
# checkpoints/hp1_lstm_selfatt_lm.pt at project root
generator = HPTextGenerator(ckpt_path="../checkpoints/hp1_lstm_selfatt_lm.pt")

@app.route("/", methods=["GET", "POST"])
def index():
    output = ""
    prompt = ""
    temperature = 0.9
    max_new_tokens = 80

    if request.method == "POST":
        prompt = request.form.get("prompt", "")
        temperature = float(request.form.get("temperature", 0.9))
        max_new_tokens = int(request.form.get("max_new_tokens", 80))

        if prompt.strip():
            output = generator.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature
            )

    return render_template(
        "index.html",
        prompt=prompt,
        output=output,
        temperature=temperature,
        max_new_tokens=max_new_tokens
    )

if __name__ == "__main__":
    app.run(debug=True)
