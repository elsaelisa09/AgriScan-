# AgriScan: Chilli Leaf Disease Detection

AgriScan is a deep learning-based application designed to detect and classify diseases in chilli leaves. Built using the EfficientNet-B0 architecture, it provides an interactive interface for farmers and researchers to identify 7 types of diseases and healthy leaves, along with actionable recommendations and an AI-powered consultation chatbot.

## 🚀 Features

- **Disease Detection:** Classifies chilli leaves into 8 categories (7 diseases + healthy).
- **High Accuracy:** Powered by EfficientNet-B0 fine-tuned on a specialized dataset.
- **Interactive UI:** A user-friendly interface built with Gradio for easy image uploads and analysis.
- **Actionable Insights:** Provides immediate penanganan (treatment) recommendations for each detected disease.
- **AI Assistant:** Integrated chatbot (via OpenRouter) for further consultation regarding chilli plant health.
- **Kaggle Ready:** Includes a specialized notebook for training on Kaggle GPUs.

## 🦠 Supported Classes

1.  **Anthracnose** (`Chilli__Anthracnos`)
2.  **Damping Off** (`Chilli__Damping_Off`)
3.  **Leaf Curl Virus** (`Chilli__Leaf_Curl_Virus`)
4.  **Leaf Spot** (`Chilli__Leaf_Spot`)
5.  **Veinal Mottle Virus** (`Chilli__Veinal_Mottle_Virus`)
6.  **Whitefly** (`Chilli __Whitefly`)
7.  **Yellowish** (`Chilli __Yellowish`)
8.  **Healthy** (`Chilli___healthy`)

## 🛠️ Tech Stack

- **Deep Learning:** PyTorch, Torchvision
- **Model Architecture:** EfficientNet-B0
- **Web Interface:** Gradio
- **Language Model:** OpenRouter API (for the chatbot)
- **Environment:** Python 3.9+

## 📁 Project Structure

```text
├── app.py              # Main Gradio application
├── kaggle.ipynb        # Training notebook for Kaggle
├── kaggle.md           # Documentation for Kaggle training
├── requirements.txt    # Project dependencies
├── dataset/            # Dataset for training, validation, and testing
├── output/             # Training outputs (model, metrics, logs)
├── src/                # Source code for training and evaluation
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── inference.py
│   ├── main.py
│   ├── models.py
│   └── train.py
└── testing/            # Sample images for testing
```

## ⚙️ Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/YOUR_USERNAME/agriscan.git
    cd agriscan
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up environment variables:**
    Create a `.env` file in the root directory:
    ```env
    OPENROUTER_API_KEY=your_api_key_here
    MODEL_PATH=output/best_model.pth
    ```

## 🖥️ Usage

### Running the App
To start the Gradio interface:
```bash
python app.py
```
Open the provided local URL in your browser.

### Training the Model
To start a new training session locally:
```bash
python src/main.py
```
Or use `kaggle.ipynb` to train on Kaggle.

## 📊 Training Results
The model saves training metrics, loss curves, and confusion matrices in the `output/` folder after every training session.

## 📝 License
This project is licensed under the MIT License.
