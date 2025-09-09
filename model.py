import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from pathlib import Path
import shutil
import tensorflow as tf

physical_devices = tf.config.list_physical_devices()
print("Available devices:", physical_devices)

# Use Metal Performance Shaders if available
try:
    tf.config.experimental.set_visible_devices(
        tf.config.list_physical_devices('GPU'), 'GPU'
    )
    # Configure for Metal
    tf.config.experimental.set_memory_growth(
        tf.config.list_physical_devices('GPU')[0], True
    )
    print("Metal acceleration enabled")
except:
    print("No GPU found or error configuring Metal")

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
IMG_SIZE = 224  # MobileNetV2 default input size
BATCH_SIZE = 32  # Increased batch size since MobileNetV2 is more efficient
EPOCHS = 15
LEARNING_RATE = 0.001

# Enable mixed precision for faster training
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')

def prepare_dataset():
    """
    Organize dataset into train/val/test splits with the following structure:
    data/
    ├── train/
    │   ├── crack/
    │   └── no_crack/
    ├── val/
    │   ├── crack/
    │   └── no_crack/
    └── test/
    │   ├── crack/
    │   └── no_crack/
    """
    # Create directory structure
    data_dir = Path("data")
    if data_dir.exists():
        shutil.rmtree(data_dir)
    
    for split in ["train", "val", "test"]:
        for label in ["crack", "no_crack"]:
            os.makedirs(data_dir / split / label, exist_ok=True)
    
    # Find all images and organize by category
    crack_imgs = []
    no_crack_imgs = []
    
    # Updated structure based on your directory layout:
    # - Decks/Cracked and Decks/Non-cracked
    # - Walls/Cracked and Walls/Non-cracked
    # - Pavements/Cracked and Pavements/Non-cracked
    # These folders are directly in the working directory
    categories = ["Decks", "Walls", "Pavements"]
    
    for category in categories:
        crack_dir = os.path.join(category, "Cracked")
        no_crack_dir = os.path.join(category, "Non-cracked")
        
        if os.path.exists(crack_dir):
            crack_imgs.extend([os.path.join(crack_dir, img) for img in os.listdir(crack_dir) if img.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))])
        else:
            print(f"Warning: {crack_dir} directory not found")
        
        if os.path.exists(no_crack_dir):
            no_crack_imgs.extend([os.path.join(no_crack_dir, img) for img in os.listdir(no_crack_dir) if img.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))])
        else:
            print(f"Warning: {no_crack_dir} directory not found")
    
    print(f"Found {len(crack_imgs)} crack images and {len(no_crack_imgs)} no-crack images")
    
    if len(crack_imgs) == 0 or len(no_crack_imgs) == 0:
        raise ValueError("No images found in the expected directories. Please check directory structure.")
    
    # Split data into train (70%), validation (15%), and test (15%)
    train_crack, temp_crack = train_test_split(crack_imgs, test_size=0.3, random_state=42)
    val_crack, test_crack = train_test_split(temp_crack, test_size=0.5, random_state=42)
    
    train_no_crack, temp_no_crack = train_test_split(no_crack_imgs, test_size=0.3, random_state=42)
    val_no_crack, test_no_crack = train_test_split(temp_no_crack, test_size=0.5, random_state=42)
    
    # Copy images to their respective directories
    def copy_images(image_list, target_dir):
        for img_path in image_list:
            shutil.copy2(img_path, target_dir)
            
    copy_images(train_crack, data_dir / "train" / "crack")
    copy_images(val_crack, data_dir / "val" / "crack")
    copy_images(test_crack, data_dir / "test" / "crack")
    
    copy_images(train_no_crack, data_dir / "train" / "no_crack")
    copy_images(val_no_crack, data_dir / "val" / "no_crack")
    copy_images(test_no_crack, data_dir / "test" / "no_crack")
    
    # Print split statistics
    print(f"Training: {len(train_crack)} crack, {len(train_no_crack)} no-crack")
    print(f"Validation: {len(val_crack)} crack, {len(val_no_crack)} no-crack")
    print(f"Testing: {len(test_crack)} crack, {len(test_no_crack)} no-crack")
    
    return data_dir

def create_data_generators(data_dir):
    """Create data generators for training, validation, and testing"""
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,  # Added vertical flip for more variation
        brightness_range=[0.8, 1.2],  # Added brightness variation
        fill_mode='nearest'
    )
    
    # Only rescaling for validation and test
    valid_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        data_dir / 'train',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )
    
    validation_generator = valid_test_datagen.flow_from_directory(
        data_dir / 'val',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )
    
    test_generator = valid_test_datagen.flow_from_directory(
        data_dir / 'test',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    return train_generator, validation_generator, test_generator

def build_model():
    """Build and compile the MobileNetV2 model fine-tuned for crack detection"""
    # Load the MobileNetV2 model with pre-trained ImageNet weights
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # Freeze the base model layers
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)  # Increased dropout for better regularization
    predictions = Dense(1, activation='sigmoid')(x)
    
    # Create the full model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), 
                 tf.keras.metrics.AUC()]  # Added AUC metric
    )
    
    return model, base_model

def train_model(model, train_generator, validation_generator):
    """Train the model with callbacks for early stopping and learning rate reduction"""
    # Set up callbacks
    checkpoint = ModelCheckpoint(
        'best_mobilenet_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    # Train the model
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE + (1 if train_generator.samples % BATCH_SIZE != 0 else 0),
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE + (1 if validation_generator.samples % BATCH_SIZE != 0 else 0),
        callbacks=[checkpoint, early_stop, reduce_lr]
    )
    
    return history

def unfreeze_and_train(model, base_model, train_generator, validation_generator):
    """Unfreeze some layers of the base model and continue training with a lower learning rate"""
    # Unfreeze the last 30 layers of the MobileNetV2 base model
    # MobileNetV2 has 154 layers, so we'll unfreeze the last ~20%
    for layer in base_model.layers[-30:]:
        layer.trainable = True
    
    # Compile the model with a lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE / 10),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), 
                 tf.keras.metrics.AUC()]
    )
    
    # Set up callbacks
    checkpoint = ModelCheckpoint(
        'best_mobilenet_fine_tuned.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
    
    # Train the model
    fine_tune_history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE + (1 if train_generator.samples % BATCH_SIZE != 0 else 0),
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE + (1 if validation_generator.samples % BATCH_SIZE != 0 else 0),
        callbacks=[checkpoint, early_stop, reduce_lr]
    )
    
    return fine_tune_history

def evaluate_model(model, test_generator):
    """Evaluate the model on the test set and visualize results"""
    # Get predictions
    test_generator.reset()
    predictions = model.predict(test_generator, steps=np.ceil(test_generator.samples / BATCH_SIZE))
    
    # Convert predictions to binary (0 or 1)
    predicted_classes = (predictions > 0.5).astype(int).flatten()
    
    # Get true labels
    true_classes = test_generator.classes
    
    # Classification report
    class_names = list(test_generator.class_indices.keys())
    report = classification_report(true_classes, predicted_classes, target_names=class_names)
    print("\nClassification Report:")
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('mobilenet_confusion_matrix.png')
    plt.close()
    
    # ROC Curve and AUC
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(true_classes, predictions)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig('mobilenet_roc_curve.png')
    plt.close()
    
    # Precision-Recall Curve (added)
    from sklearn.metrics import precision_recall_curve, average_precision_score
    precision, recall, _ = precision_recall_curve(true_classes, predictions)
    avg_precision = average_precision_score(true_classes, predictions)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, 
             label=f'Precision-Recall curve (AP = {avg_precision:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.savefig('mobilenet_precision_recall_curve.png')
    plt.close()
    
    return report, cm, roc_auc

def plot_training_history(history, fine_tune_history=None):
    """Plot the training and validation accuracy and loss curves"""
    plt.figure(figsize=(14, 10))
    
    # Plot accuracy
    plt.subplot(2, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    
    if fine_tune_history:
        # Plot fine-tuning accuracy starting from where the first training left off
        epochs = range(len(history.history['accuracy']))
        fine_tune_epochs = range(len(history.history['accuracy']), 
                               len(history.history['accuracy']) + len(fine_tune_history.history['accuracy']))
        
        plt.plot(fine_tune_epochs, fine_tune_history.history['accuracy'], label='Fine-tune Train Accuracy')
        plt.plot(fine_tune_epochs, fine_tune_history.history['val_accuracy'], label='Fine-tune Validation Accuracy')
    
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    
    # Plot loss
    plt.subplot(2, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    
    if fine_tune_history:
        # Plot fine-tuning loss
        plt.plot(fine_tune_epochs, fine_tune_history.history['loss'], label='Fine-tune Train Loss')
        plt.plot(fine_tune_epochs, fine_tune_history.history['val_loss'], label='Fine-tune Validation Loss')
    
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    
    # Plot precision
    plt.subplot(2, 2, 3)
    plt.plot(history.history['precision'], label='Train Precision')
    plt.plot(history.history['val_precision'], label='Validation Precision')
    
    if fine_tune_history:
        plt.plot(fine_tune_epochs, fine_tune_history.history['precision'], label='Fine-tune Train Precision')
        plt.plot(fine_tune_epochs, fine_tune_history.history['val_precision'], label='Fine-tune Validation Precision')
    
    plt.title('Model Precision')
    plt.ylabel('Precision')
    plt.xlabel('Epoch')
    plt.legend()
    
    # Plot recall
    plt.subplot(2, 2, 4)
    plt.plot(history.history['recall'], label='Train Recall')
    plt.plot(history.history['val_recall'], label='Validation Recall')
    
    if fine_tune_history:
        plt.plot(fine_tune_epochs, fine_tune_history.history['recall'], label='Fine-tune Train Recall')
        plt.plot(fine_tune_epochs, fine_tune_history.history['val_recall'], label='Fine-tune Validation Recall')
    
    plt.title('Model Recall')
    plt.ylabel('Recall')
    plt.xlabel('Epoch')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('mobilenet_training_history.png')
    plt.close()

def visualize_predictions(model, test_generator, num_images=10):
    """Visualize model predictions on random test images"""
    test_generator.reset()
    
    # Get a batch of test images
    images, labels = next(test_generator)
    
    # Make predictions
    predictions = model.predict(images)
    predicted_classes = (predictions > 0.5).astype(int).flatten()
    
    # Plot images with predictions
    plt.figure(figsize=(15, num_images * 2))
    
    for i in range(min(num_images, len(images))):
        plt.subplot(num_images, 2, i*2 + 1)
        plt.imshow(images[i])
        true_label = "Crack" if labels[i] == 1 else "No Crack"
        pred_label = "Crack" if predicted_classes[i] == 1 else "No Crack"
        color = "green" if true_label == pred_label else "red"
        plt.title(f"True: {true_label}\nPredicted: {pred_label}", color=color)
        plt.axis('off')
        
        # Plot probability distribution
        plt.subplot(num_images, 2, i*2 + 2)
        plt.bar(['No Crack', 'Crack'], [1-predictions[i][0], predictions[i][0]])
        plt.title(f"Prediction probability: {predictions[i][0]:.4f}")
        plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('mobilenet_prediction_samples.png')
    plt.close()

def save_model_for_mobile(model):
    """Save the model in TFLite format for mobile deployment"""
    # Save the Keras model first
    model.save('mobilenet_crack_detection.h5')
    
    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Enable quantization for smaller model size
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Convert to TFLite model
    tflite_model = converter.convert()
    
    # Save the TFLite model
    with open('mobilenet_crack_detection.tflite', 'wb') as f:
        f.write(tflite_model)
    
    print("Model saved in TFLite format for mobile deployment")
    
    # Generate representative dataset for quantization
    def representative_dataset():
        for _ in range(100):
            # Use a batch from the validation set
            data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3) * 255.0
            yield [data.astype(np.float32)]
    
    # Convert to fully quantized model for even smaller size and better performance
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    converter.representative_dataset = representative_dataset
    
    tflite_quant_model = converter.convert()
    
    # Save the quantized model
    with open('mobilenet_crack_detection_quantized.tflite', 'wb') as f:
        f.write(tflite_quant_model)
    
    print("Quantized model saved for mobile deployment")
    
    # Print model size comparison
    print(f"Original TFLite model size: {len(tflite_model) / 1024:.2f} KB")
    print(f"Quantized TFLite model size: {len(tflite_quant_model) / 1024:.2f} KB")

def main():
    """Main function to orchestrate the workflow"""
    # Prepare dataset
    data_dir = prepare_dataset()
    
    # Create data generators
    train_generator, validation_generator, test_generator = create_data_generators(data_dir)
    
    # Build model
    model, base_model = build_model()
    print("Model summary:")
    model.summary()
    
    # Train model with frozen base layers
    print("\nTraining model with frozen base layers...")
    history = train_model(model, train_generator, validation_generator)
    
    # Evaluate model after initial training
    print("\nEvaluating model after initial training:")
    evaluate_model(model, test_generator)
    
    # Fine-tune model by unfreezing some layers
    print("\nFine-tuning model by unfreezing some layers...")
    fine_tune_history = unfreeze_and_train(model, base_model, train_generator, validation_generator)
    
    # Evaluate fine-tuned model
    print("\nEvaluating fine-tuned model:")
    evaluate_model(model, test_generator)
    
    # Plot training history
    plot_training_history(history, fine_tune_history)
    
    # Visualize predictions
    visualize_predictions(model, test_generator)
    
    # Save model for mobile deployment
    save_model_for_mobile(model)
    
    print("\nModel training and evaluation complete!")
    print("Saved files:")
    print("- best_mobilenet_model.h5 (model after initial training)")
    print("- best_mobilenet_fine_tuned.h5 (model after fine-tuning)")
    print("- mobilenet_crack_detection.tflite (TFLite model for mobile)")
    print("- mobilenet_crack_detection_quantized.tflite (Quantized TFLite model)")
    print("- mobilenet_confusion_matrix.png")
    print("- mobilenet_roc_curve.png")
    print("- mobilenet_precision_recall_curve.png")
    print("- mobilenet_training_history.png")
    print("- mobilenet_prediction_samples.png")

if __name__ == "__main__":
    main()