# Handwritten Character Recognition

A handwritten character recognition system built using **PyTorch** and a **Convolutional Neural Network (CNN)**. It classifies individual handwritten digits and alphabets using the EMNIST Balanced dataset.

## Features

- Recognizes handwritten digits and letters across 47 classes.
- Uses a CNN implemented with PyTorch.
- Includes model training and evaluation scripts.
- Generates a confusion matrix and sample prediction visualizations.
- Provides an interactive interface using Streamlit, where users can draw a character and get predictions.

## Dataset

This project uses the **[EMNIST Balanced](https://www.nist.gov/itl/products-and-services/emnist-dataset)** dataset.

- Training samples: 112,800
- Testing samples: 18,800
- Number of classes: 47
- Image dimensions: 28 × 28 pixels

The dataset contains handwritten digits and uppercase and selected lowercase letters.

## Model Architecture

The classification model is a CNN consisting of:

- Two convolutional layers with ReLU activation.
- Two max-pooling layers.
- A fully connected layer.
- Dropout for regularization.
- An output layer with 47 classes.

The model is trained using:

- **Optimizer:** Adam
- **Loss function:** Cross-Entropy Loss
- **Learning rate:** 0.001
- **Epochs:** 5

## Project Structure

```text
handwritten-character-recognition/
├── models/
│   └── character_cnn.pth
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
├── app.py
├── confusion_matrix.png
├── sample_predictions.png
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/octocat317/handwritten-character-recognition.git
cd handwritten-character-recognition
```

Install the required dependencies:

```bash
pip install torch torchvision matplotlib numpy streamlit streamlit-drawable-canvas opencv-python
```

## Training

Run the training script from the project root:

```bash
python -m src.train
```

The trained model is saved in the `models/` directory.

## Evaluation

Evaluate the trained model:

```bash
python -m src.evaluate
```

This evaluates the model on the test dataset and generates the confusion matrix and sample prediction visualizations.

## Running the Application

Launch the interactive Streamlit application:

```bash
streamlit run app.py
```

Draw a handwritten character on the canvas to receive the model's top three predictions and their confidence scores.

## Results

**Test Accuracy: 86.54%**

### Confusion Matrix

![Normalized confusion matrix](confusion_matrix.png)

*Normalized confusion matrix of the CNN model on the EMNIST Balanced test dataset.*

### Sample Predictions

![Sample predictions](sample_predictions.png)

*Sample handwritten character predictions, showing both correctly classified and misclassified examples.*

## Future Improvements

- Extend recognition from individual characters to complete words and sentences.
- Explore sequence-based architectures such as CNN-LSTM or CRNN.
- Improve classification accuracy through data augmentation and model tuning.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- OpenCV
- Streamlit

## License

This project is intended for educational purposes. The EMNIST dataset is subject to its own licensing and usage terms.
