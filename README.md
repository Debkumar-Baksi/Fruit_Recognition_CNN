# Fruit Recognition CNN

This project implements a Convolutional Neural Network (CNN) using TensorFlow and Keras to classify different types of fruits from images. 

## Features

- Automated image data preprocessing, normalization, and augmentation using `ImageDataGenerator`.
- Custom CNN architecture with convolutional, max pooling, dense, dropout, and softmax classification layers.
- Model training capabilities with validation splits.
- Script to test individual fruit images against the trained model.

## Project Layout

- `main.py`: Script for building, training, and saving the CNN model.
- `testing.py`: Script for loading the saved model and predicting the class of a test image.
- `fruit_recognition_model.h5`: Saved model file generated after training.
- `FruitsDB/`: Dataset directory containing training and testing images for categories such as Apples, Mangoes, and Oranges.

## How to Run

1. Train the model by running the training script:
   ```bash
   python main.py
   ```
2. Test an image using the testing script:
   ```bash
   python testing.py
   ```

For more details on how the code works, please refer to the [Guide](docs/GUIDE.md).
