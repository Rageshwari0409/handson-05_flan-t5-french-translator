# FLAN-T5 French Translation Web App

This project is a Flask-based web application that fine-tunes the `google/flan-t5-small` model using LoRA (Low-Rank Adaptation) and provides a user-friendly interface for training and inference. The main feature is translating English prompts into French using the fine-tuned model.

⚠️ **Note:** Need to first train the model using the "Train Model" button in the web interface before using it for translation. Inference will not work until the model is trained and saved.

---

## 🚀 Features

- Fine-tune FLAN-T5 with a custom dataset using LoRA.
- Web interface to trigger model training.
- Input field for users to enter prompts.
- Real-time translation output in a chat-style interface.
- Clear messages and reset functionality.

---

## 🗂️ Project Structure flan_t5_french_translator/
├── app.py                  # Flask backend
├── templates/
│   └── index.html          # Web interface
├── data/
│   ├── train.json          # Training dataset
│   └── val.json            # Validation dataset
└── fine_tuned_model/       # Saved model after training
