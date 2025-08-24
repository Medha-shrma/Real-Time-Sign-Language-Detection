import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os  # Import os to use os.path.exists

# --- Configuration ---
# File paths for extracted data and labels
X_data_path = 'X_data.pkl'
y_labels_path = 'y_labels.pkl'
# File path to save the trained model
model_save_path = 'sign_model.pkl'

def main():
    print("Starting model training...")

    # Check if the .pkl files exist before attempting to load
    if not os.path.exists(X_data_path) or not os.path.exists(y_labels_path):
        print(f"Error: Data files '{X_data_path}' or '{y_labels_path}' not found.")
        print("Please run 'python extract_features.py' first to generate these files.")
        return

    try:
        with open(X_data_path, 'rb') as f:
            X = pickle.load(f)
        with open(y_labels_path, 'rb') as f:
            y = pickle.load(f)
        # Convert to numpy arrays if they are lists
        if isinstance(X, list):
            X = np.array(X)
        if isinstance(y, list):
            y = np.array(y)
        print(f"Successfully loaded data from {X_data_path} and {y_labels_path}")
    except Exception as e:
        print(f"An error occurred while loading data: {e}")
        print("The .pkl files might be corrupted or empty. Try re-running 'extract_features.py'.")
        return

    # Check if data is empty (e.g., no hands detected in images)
    if len(X) == 0:
        print("Error: No features were extracted. The 'X_data.pkl' file is empty.")
        print("This likely means MediaPipe could not detect hands in your collected images.")
        print("Please review your 'collect_imgs.py' process and ensure hands are clearly visible.")
        return

    print(f"Loaded {len(X)} samples for training.")
    print(f"Shape of X: {X.shape}")
    print(f"Shape of y: {y.shape}")

    # Split the data into training and testing sets
    # test_size=0.2 means 20% of the data will be used for testing
    # stratify=y ensures that the proportion of classes is the same in train and test sets
    # random_state for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, stratify=y, random_state=42
    )

    print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

    # Initialize and train the RandomForestClassifier model
    # This is a robust and commonly used classification algorithm
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    print("Training RandomForestClassifier...")
    model.fit(X_train, y_train)
    print("Model training complete.")

    # Make predictions on the test set
    y_pred = model.predict(X_test)

    # Calculate the accuracy
    accuracy = accuracy_score(y_pred, y_test)

    # Print the desired output to the terminal
    print(f"\nModel trained. Accuracy on test data: {accuracy:.2f}")

    # Save the trained model
    with open(model_save_path, 'wb') as f:
        pickle.dump(model, f)

    print(f"Model saved to {model_save_path}")

if __name__ == "__main__":
    main()
