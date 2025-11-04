from flask import Flask, render_template, request, jsonify
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Trainer, TrainingArguments
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import os

app = Flask(__name__)

device = "cuda" if torch.cuda.is_available() else "cpu"
model_path = "./fine_tuned_model"

# Load model
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
    return tokenizer, model




@app.route("/")
def index():
    return render_template("index.html")

@app.route("/train", methods=["GET"])
def train_model():
    try:
        base_model_name = "google/flan-t5-small"
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name).to(device)

        lora_config = LoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=["q", "v"],
            lora_dropout=0.1,
            bias="none"
        )
        model = get_peft_model(model, lora_config)

        dataset = load_dataset("json", data_files={"train": "data/train.json", "validation": "data/val.json"})

        def preprocess(example):
            input_text = example["input_text"]
            target_text = example["target_text"]
            model_inputs = tokenizer(input_text, truncation=True, padding="max_length", max_length=128)
            labels = tokenizer(target_text, truncation=True, padding="max_length", max_length=32)
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

        tokenized_train = dataset["train"].map(preprocess)
        tokenized_val = dataset["validation"].map(preprocess)

        training_args = TrainingArguments(
            output_dir=model_path,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            num_train_epochs=1,
            learning_rate=5e-5,
            logging_steps=50,
            eval_steps=100,
            save_strategy="epoch",
            save_total_limit=2,
            fp16=True,
            report_to="none"
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val
        )

        trainer.train()

        model.save_pretrained(model_path)
        tokenizer.save_pretrained(model_path)

        #global tokenizer, model
        tokenizer, model = load_model()

        return jsonify({"message": "Training completed."})
    except Exception as e:
        return jsonify({"message": str(e)}), 500

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "")

    if not os.path.exists(model_path):
        return jsonify({"reply":"Model not found. Please train the model first."})
    else:
        tokenizer, model = load_model()

    try:
        inputs = tokenizer(user_message, return_tensors="pt").to(device)
        outputs = model.generate(**inputs, max_new_tokens=100)
        reply = tokenizer.decode(outputs[0], skip_special_tokens=True)

        return jsonify({
            "reply": reply,
            "usage": {
                "prompt_tokens": len(inputs["input_ids"][0]),
                "completion_tokens": len(outputs[0]),
                "total_tokens": len(inputs["input_ids"][0]) + len(outputs[0])
            }
        })
    except Exception as e:
        return jsonify({"reply": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
