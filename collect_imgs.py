import cv2
import os

def create_dir_if_not_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)

def capture_images_for_signs(signs, num_images=100):
    # Create directories for each sign
    for sign in signs:
        create_dir_if_not_exists(sign)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    for sign in signs:
        print(f"Get ready to capture images for sign: '{sign}'")
        print("Press 's' to start capturing images for this sign.")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            cv2.putText(frame, f"Press 's' to start capturing images for '{sign}'", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Capture Sign Images", frame)
            key = cv2.waitKey(1)
            if key == ord('s'):
                break
            elif key == 27:  # ESC key to exit
                cap.release()
                cv2.destroyAllWindows()
                return

        count = 0
        while count < num_images:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            cv2.putText(frame, f"Capturing '{sign}': Image {count+1}/{num_images}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Capture Sign Images", frame)

            key = cv2.waitKey(1)
            if key == 27:  # ESC key to exit
                cap.release()
                cv2.destroyAllWindows()
                return

            # Save the frame as an image file
            img_name = os.path.join(sign, f"{sign}_{count+1}.jpg")
            cv2.imwrite(img_name, frame)
            count += 1

        print(f"Finished capturing images for sign: '{sign}'")

    cap.release()
    cv2.destroyAllWindows()
    print("Image capture complete for all signs.")

if __name__ == "__main__":
    signs = ["hello", "thank_you", "yes", "no", "i_love_you"]
    capture_images_for_signs(signs, num_images=100)
