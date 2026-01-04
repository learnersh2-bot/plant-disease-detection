import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from utils import create_cnn_model, DISEASE_CLASSES
import os

def train_model():
    """Train model on PlantVillage dataset"""
    print("Plant Disease Model Training")
    print("Download PlantVillage dataset first:")
    print("https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset")
    
    data_dir = 'PlantVillage'
    if not os.path.exists(data_dir):
        print(f"Dataset not found at {data_dir}")
        print("Download and extract PlantVillage dataset, then rerun.")
        return
    
    img_size = (224, 224)
    batch_size = 32
    
    # Data augmentation
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        validation_split=0.2
    )
    
    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )
    
    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )
    
    # Create and train model
    model = create_cnn_model()
    
    history = model.fit(
        train_gen,
        steps_per_epoch=train_gen.samples // batch_size,
        epochs=25,
        validation_data=val_gen,
        validation_steps=val_gen.samples // batch_size
    )
    
    # Save
    os.makedirs('model', exist_ok=True)
    model.save('model/plant_disease_model.h5')
    print("Model saved: model/plant_disease_model.h5")
    print("Training complete!")

if __name__ == "__main__":
    train_model()
