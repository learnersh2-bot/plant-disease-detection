# Plant Disease Detection App

A professional Python application for detecting plant leaf diseases using deep learning.

## Features

- Live camera capture and image upload
- Leaf validation with automatic rejection of non-leaf images
- CNN model trained on PlantVillage dataset (38 disease classes)
- Real-time predictions with confidence scores
- Treatment recommendations for detected diseases
- Prediction history with image thumbnails
- Custom loading animations and responsive UI

## Installation

```bash
pip install tensorflow opencv-python pillow numpy matplotlib
```

## Usage

1. Save the provided files: `app.py`, `utils.py`, `train_model.py`
2. Run the main application:
   ```bash
   python app.py
   ```
3. For improved accuracy, train the model with PlantVillage dataset:
   ```bash
   python train_model.py
   ```

## Project Structure

```
plant_disease_app/
├── app.py          # Main application with Tkinter UI
├── utils.py        # Model, image processing, and validation
├── train_model.py  # Model training script
├── model/          # Saved CNN model weights
├── history/        # Prediction history and thumbnails
└── history.json    # History log
```

## Technical Details

- **Frontend**: Tkinter with custom animations
- **Backend**: TensorFlow/Keras CNN
- **Computer Vision**: OpenCV for camera and image processing
- **Leaf Detection**: HSV color analysis and edge detection
- **Dataset**: PlantVillage (Apple, Corn, Grape, Potato, Tomato, etc.)

The application provides farmers and researchers with instant leaf disease diagnosis and treatment guidance using only standard Python libraries.