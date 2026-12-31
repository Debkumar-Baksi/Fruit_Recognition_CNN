# Guide

## How the Code Works

The repository contains scripts to train a Convolutional Neural Network (CNN) on a structured dataset of fruit images and subsequently evaluate individual images.

## Main Modules and Functions

### `main.py`
- **Data Generators**: Uses `ImageDataGenerator` to rescale pixel values, apply shear and zoom ranges, perform horizontal flips, and split the data into training and validation sets using a 20% validation split (`validation_split=0.2`). Images are resized to `(128, 128)` with a batch size of `32`.
- **Model Architecture**: Builds a sequential model consisting of:
  - A 2D Convolutional layer with 32 filters, a `(3, 3)` kernel, and ReLU activation, taking input shapes of `(128, 128, 3)`.
  - A MaxPooling2D layer with a `(2, 2)` pool size.
  - A second 2D Convolutional layer with 64 filters and a `(3, 3)` kernel with ReLU activation.
  - A second MaxPooling2D layer.
  - A Flatten layer.
  - A Dense layer with 128 units and ReLU activation.
  - A Dropout layer with a rate of `0.5`.
  - A final Dense output layer with softmax activation matching the number of classes.
- **Compilation and Training**: Compiled using the `adam` optimizer and `categorical_crossentropy` loss function. The model is trained for 15 epochs.
- **Persistence**: Saves the resulting model weights and architecture to `fruit_recognition_model.h5`.

### `testing.py`
- **Model Loading**: Loads the pre-trained model from `fruit_recognition_model.h5`.
- **Preprocessing**: Loads a target image path, resizes it to `(128, 128)`, converts it to an array, expands dimensions to match batch formatting, and normalizes pixel values by dividing by 255.0.
- **Inference**: Predicts probabilities across defined class labels and outputs the predicted class name.

## Configuration

- **Target Image Size**: `128 x 128` pixels
- **Batch Size**: `32`
- **Epochs**: `15`
- **Validation Split**: `0.2` (20%)
- **Class Labels**: `['Apples', 'Mangoes', 'Oranges']`

## Inputs and Outputs

- **Inputs**: Images organized inside the `FruitsDB` directory structure under class subdirectories and split folders (`Train` / `Test`).
- **Outputs**: 
  - Trained model file: `fruit_recognition_model.h5`
  - Console output displaying predicted fruit classes during testing.
