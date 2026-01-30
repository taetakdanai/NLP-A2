# A2 Language Model — Harry Potter 1 (LSTM + Self-Attention)

## Overview

This project implements a **word-level language model** trained on  
*Harry Potter and the Sorcerer’s Stone* using **LSTM with Self-Attention**.

The model is trained to generate coherent and stylistically consistent text
given an input prompt. A simple **web application** is provided to interactively
demonstrate text generation.

This project was developed for **AT82.05 Artificial Intelligence: Natural Language Understanding (NLU)** — Assignment 2.

---

## Task 1 — Dataset

### Dataset Description

- **Dataset:** *Harry Potter and the Sorcerer’s Stone*
- **Source:** Hugging Face — `elricwan/HarryPotter`
- **Link:** https://huggingface.co/datasets/elricwan/HarryPotter
- **Format:** Plain text
- **Usage:** Educational, non-commercial

The dataset is text-rich and suitable for language modeling due to its narrative
structure, dialogue, and long-term dependencies.

> **Note:** The dataset may be copyrighted. It is used strictly for educational,
> non-commercial purposes and is not redistributed in this repository.

---

## Task 2 — Model Training

### 2.1 Text Preprocessing

1. Normalize whitespace and remove excessive newlines  
2. Tokenize text into words and punctuation using a regex tokenizer  
3. Build a frequency-based vocabulary (max 20,000 tokens)  
4. Convert tokens to integer IDs (`stoi`)  
5. Create fixed-length sequences (`seq_len = 64`) for next-token prediction  

---

### 2.2 Model Architecture

```
Embedding → 2-layer LSTM → Self-Attention (causal) → Linear
```

- Embedding layer maps token IDs to vectors
- LSTM captures sequential context
- Self-attention models long-range dependencies
- Causal mask prevents attending to future tokens
- Linear head predicts next-token probabilities

Architecture and attention masking are adapted from the provided `LSTM LM.ipynb`.

---

### 2.3 Training Details

- Loss: Cross-entropy
- Optimizer: Adam (lr = 3e-4)
- Batch size: 32
- Gradient clipping: 1.0
- Epochs: 5
- Metrics: Loss and Perplexity

---

### 2.4 Training Results

The model was trained for 5 epochs on *Harry Potter and the Sorcerer’s Stone*.
We report both **loss** and **perplexity**, where lower values indicate better
next-token prediction performance.

| Epoch | Train Loss | Train Perplexity | Validation Loss | Validation Perplexity |
|------:|-----------:|-----------------:|----------------:|----------------------:|
| 1 | 5.996 | 401.77 | 5.428 | 227.69 |
| 2 | 5.024 | 151.96 | 5.031 | 153.12 |
| 3 | 4.594 | 98.84 | 4.819 | 123.77 |
| 4 | 4.306 | 74.15 | 4.710 | 110.99 |
| 5 | 4.085 | 59.42 | 4.640 | 103.53 |

**Observation:**  
Both training and validation loss decrease consistently across epochs,
indicating that the model successfully learns the statistical structure and
writing style of the dataset. Validation loss remains close to training loss,
suggesting limited overfitting.

---

## Task 3 — Web Application

### Features

- Text input box for prompt
- Temperature control (randomness)
- Max new tokens control
- Generated continuation display

---

### What is Temperature?

Temperature controls randomness during generation:

- Low (<0.5): deterministic, repetitive
- Medium (0.8–1.0): balanced coherence and creativity
- High (>1.2): more random, less grammatical

---

### Web App ↔ Model Interface

1. Flask loads a trained PyTorch checkpoint at startup  
2. User submits a prompt via HTML form  
3. Backend tokenizes and numericalizes input  
4. Model generates text autoregressively with causal attention  
5. Output is detokenized and displayed to the user  

---

## How to Run the Web App

```bash
pip install -r app/requirements.txt
cd app
python app.py
```

Open: http://127.0.0.1:5000/

## Web Application Demo

![Web application interface showing text prompt input and generated output](images/app_image.png)

---

## Acknowledgements

- Hugging Face Datasets
- PyTorch
- Course-provided `LSTM LM.ipynb`
