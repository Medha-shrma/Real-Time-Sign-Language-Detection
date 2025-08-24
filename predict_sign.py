import cv2
import mediapipe as mp
import numpy as np
import pickle

# Load the pickle model
with open("sign_model.pkl", "rb") as f:
    model = pickle.load(f)

# Define the mapping of predicted labels to sign meanings
sign_labels = {
    'hello': 'Hello',
    'thank_you': 'Thank You',
    'yes': 'Yes',
    'no': 'No',
    'i_love_you': 'I Love You'
    # Add other labels as per your model training
}

# List of class names in the order used during training (sorted folder names)
signs = ['hello', 'i_love_you', 'no', 'thank_you', 'yes']

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Open webcam
cap = cv2.VideoCapture(0)

# Define a function to extract hand landmarks as features
def extract_hand_landmarks(hand_landmarks):
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.append(lm.x)
        landmarks.append(lm.y)
        landmarks.append(lm.z)
    return landmarks

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally for natural interaction
    frame = cv2.flip(frame, 1)

    # Convert the frame color to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame and detect hands
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Draw hand landmarks on the frame
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract features
            features = extract_hand_landmarks(hand_landmarks)
            features = np.array(features).reshape(1, -1)

            # Predict using the loaded model
            predicted_label_idx = model.predict(features)[0]

            # Debug prints for diagnosis
            print(f"Predicted label index: {predicted_label_idx}")

            # Map numeric prediction to string label
            if 0 <= predicted_label_idx < len(signs):
                predicted_sign = signs[predicted_label_idx]
            else:
                predicted_sign = "Unknown"

            # Debug print predicted sign
            print(f"Predicted sign: {predicted_sign}")

            # Get the meaning from the label mapping
            sign_meaning = sign_labels.get(predicted_sign, predicted_sign)

            # Display only the meaning on the frame (remove prediction display)
            cv2.putText(frame, f'{sign_meaning}', (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

    # Show the frame
    cv2.imshow('Sign Language Predictor', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
hands.close()
cap.release()
cv2.destroyAllWindows()
print("Prediction script finished.")
