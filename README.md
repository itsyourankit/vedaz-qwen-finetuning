# 🔮 Vedaz Qwen Fine-Tuning Project

> Fine-tuning a Qwen/Qwen2.5 language model for **Vedaz AI** to provide compassionate, balanced, and non-fatalistic Vedic astrology guidance.

---

## 📌 Project Overview

This project was developed as part of the **Vedaz AI Internship Assessment**.

The objective was to fine-tune a **Qwen/Qwen2.5 instruction model** using the provided Vedaz astrology conversation dataset and evaluate its responses on real-life user queries.

The project demonstrates the complete workflow from dataset preparation to model training, inference, and deployment planning.

---

## 🚀 Features

- ✅ Fine-tuned Qwen/Qwen2.5 model
- ✅ LoRA (Low-Rank Adaptation) based training
- ✅ Hugging Face Transformers + TRL + PEFT
- ✅ Google Colab GPU training
- ✅ Real-life conversation testing
- ✅ Deployment plan using vLLM

---

## 📂 Project Structure

```text
VEDAZ-QWEN/
│
├── configs/
│   └── training_config.py
│
├── dataset/
│   └── formatted.json
│
├── scripts/
│   └── train.py
│
├── outputs/
│   └── final_model/
│
├── requirements.txt
└── README.md
```

---

## 🛠 Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- TRL (SFTTrainer)
- PEFT (LoRA)
- Datasets
- Google Colab
- Qwen / Qwen2.5

---

## 📊 Training Summary

| Parameter | Value |
|-----------|-------|
| Base Model | Qwen / Qwen2.5 |
| Training Method | LoRA Fine-Tuning |
| Framework | Transformers + TRL + PEFT |
| Platform | Google Colab |
| GPU | Tesla T4 |
| Dataset | Vedaz Astrology Conversations |

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/itsyourankit/vedaz-qwen-finetuning.git
cd vedaz-qwen-finetuning
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Training

Run the training script:

```bash
python -m scripts.train
```

The trained model will be saved inside:

```text
outputs/final_model
```

---

## 💬 Sample Use Cases

The model was tested on realistic astrology-related conversations such as:

- ❤️ Relationship & Breakup Guidance
- 💼 Career Confusion
- 📈 Business Decisions
- 💍 Marriage Timing
- 💰 Financial Stability
- 👨‍👩‍👧 Family Issues
- 💼 Job Switching
- 🧘 Stress & Anxiety

The objective is to provide **empathetic and balanced guidance**, not deterministic predictions.

---

## 🚀 Deployment (vLLM)

High-level deployment steps:

1. Upload the trained model to a GPU-enabled VPS
2. Install Python, PyTorch, Transformers, and vLLM
3. Launch the vLLM API server
4. Connect the application to the API endpoint

Example:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/final_model \
  --host 0.0.0.0 \
  --port 8000
```

---

## 📈 Future Improvements

- Expand the training dataset
- Improve prompt formatting consistency
- Hyperparameter tuning
- Response quality evaluation
- Merge LoRA adapter into the base model
- Production deployment with monitoring

---

## 📌 Project Status

✅ Dataset Preparation Completed

✅ Model Fine-Tuning Completed

✅ Inference Testing Completed

✅ Google Colab Training Completed

✅ Deployment Plan Documented

---

## 👨‍💻 Author

**Ankit**

GitHub: https://github.com/itsyourankit

---

## ⭐ Acknowledgements

- Vedaz AI for providing the assessment dataset and problem statement.
- Hugging Face for the open-source ecosystem.
- Qwen Team for the base language model.

---

> **Note:**  
> This repository was created for the **Vedaz AI Internship Assessment** and is intended for educational and evaluation purposes.
