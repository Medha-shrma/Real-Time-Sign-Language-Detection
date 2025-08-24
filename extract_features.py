import os
import cv2
import mediapipe as mp
import pickle

# ------------------------------------------------------------------
# Point to the folder that **actually** contains your class folders.
# If your structure is:
#   D:\visual studios\python\hello\
#   D:\visual studios\python\yes\
#   ...
# then set DATA_DIR = "."
# ------------------------------------------------------------------
DATA_DIR = "."           # <- change "data" ➜ "."

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)

data, labels = [], []
signs = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(d)])

for label_idx, sign in enumerate(signs):
    sign_path = os.path.join(DATA_DIR, sign)
    for img_name in os.listdir(sign_path):
        img_path = os.path.join(sign_path, img_name)
        img      = cv2.imread(img_path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result  = hands.process(img_rgb)

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            coords = []
            for lm in hand_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            data.append(coords)
            labels.append(label_idx)

# ------------- save to disk ---------------------------------------
with open("X_data.pkl", "wb") as f:
    pickle.dump(data, f)
with open("y_labels.pkl", "wb") as f:
    pickle.dump(labels, f)

print(f"✅  Feature extraction complete! Total samples saved: {len(data)}")
print(f"Classes (label order): {signs}")
