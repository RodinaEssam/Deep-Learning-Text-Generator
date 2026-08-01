# Deep Learning Text Generator

A deep learning project that generates text using Recurrent Neural Networks (RNN), Long Short-Term Memory (LSTM), and Gated Recurrent Unit (GRU) models. The project includes a Streamlit web application that allows users to generate text interactively by selecting a trained model, entering seed text, and adjusting generation parameters.

---

## Features

- Interactive Streamlit interface
- Supports four deep learning architectures:
  - RNN
  - RNN with attention
  - LSTM
  - GRU
- Adjustable text generation length
- Temperature-based sampling for more or less creative outputs
- Loads trained TensorFlow/Keras models dynamically
- Uses TensorFlow TextVectorization for preprocessing

---
## Running the Application

Start the Streamlit app:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## How to Use

1. Select a model:
   - RNN
   - LSTM
   - GRU

2. Enter a seed sentence.

Example:

```
harry went to
```

3. Choose:
   - Number of words to generate
   - Temperature

4. Click **Generate**.

The model will generate the continuation of the text.

---

## Generation Parameters

### Number of Words

Controls how many new words the model generates.

### Temperature

Controls randomness during prediction.

- **0.2 – 0.5**
  - More predictable output
- **1.0**
  - Balanced output
- **1.5 – 2.0**
  - More creative and random output

---

## Models

The project compares three sequence models:

| Model | Description |
|--------|-------------|
| RNN | Basic recurrent neural network |
| LSTM | Handles long-term dependencies using memory cells |
| GRU | Lightweight alternative to LSTM with fewer parameters |

---

## Technologies Used

- Python
- TensorFlow / Keras
- Streamlit
- NumPy

---
