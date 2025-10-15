import cv2
import os
import mediapipe as mp
import numpy as np
import time


class CreateDatasetOriginal:
    def __init__(self):
        # MediaPipe hand detection initialization
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Data storage path
        self.data_path = "dataset"
        if not os.path.exists(self.data_path):
            os.makedirs(self.data_path)

    def create_dataset(self, gesture_name, num_images=1200):
        """
        Create dataset - save cropped hand region images

        Args:
            gesture_name: Gesture name (like 'A', 'B', 'C' etc. chord names)
            num_images: Number of images to collect
        """
        # Create gesture-specific folder
        gesture_path = os.path.join(self.data_path, gesture_name)
        if not os.path.exists(gesture_path):
            os.makedirs(gesture_path)

        # Check existing images and start counting from there
        existing_files = [f for f in os.listdir(gesture_path) if f.endswith('.jpg') and f.startswith(gesture_name)]
        start_count = len(existing_files)
        print(f"Found {start_count} existing images for gesture '{gesture_name}'")
        print(f"Will start counting from {start_count}")

        # Open camera
        cap = cv2.VideoCapture(0)

        # Check if camera opened successfully
        if not cap.isOpened():
            print("Error: Could not open camera")
            return 0

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        count = start_count  # Start from existing count
        collecting = False
        last_save_time = 0
        save_interval = 0.1  # Minimum interval between saves (seconds)
        target_total = start_count + num_images  # Total target including existing

        print(f"Starting dataset creation for gesture '{gesture_name}'")
        print(f"Target: collect {num_images} new images (total will be {target_total})")
        print("Controls:")
        print("  's' - Start collection mode")
        print("  'c' - Capture image (when hand detected)")
        print("  'q' - Quit")
        print("  SPACE - Auto-capture mode (captures when hand detected)")
        print("\n📋 IMPORTANT:")
        print("  1. First press 's' to start collection mode")
        print("  2. Place your hand in the camera view")
        print("  3. Press 'c' to manually save each image")
        print("  4. OR press SPACE for automatic saving when hand detected")
        print("\nWaiting for input...")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame from camera")
                    break

                # Flip frame horizontally (mirror effect)
                frame = cv2.flip(frame, 1)
                original_frame = frame.copy()  # Save original image

                # Convert to RGB format for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb_frame)

                # Draw hand landmarks on preview (for preview only, not saved)
                preview_frame = frame.copy()
                hand_detected = False
                x_min, y_min, x_max, y_max = 0, 0, 0, 0

                if results.multi_hand_landmarks:
                    hand_detected = True
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw hand landmarks on preview image
                        self.mp_draw.draw_landmarks(
                            preview_frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                        # Get hand bounding box (for cropping original image)
                        landmarks = hand_landmarks.landmark
                        h, w, c = frame.shape

                        # Calculate hand region bounding box
                        x_coords = [int(landmark.x * w) for landmark in landmarks]
                        y_coords = [int(landmark.y * h) for landmark in landmarks]

                        x_min, x_max = max(0, min(x_coords) - 50), min(w, max(x_coords) + 50)
                        y_min, y_max = max(0, min(y_coords) - 50), min(h, max(y_coords) + 50)

                        # Draw bounding box on preview image
                        cv2.rectangle(preview_frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                # Display status information
                status_text = f"Gesture: {gesture_name} | Current: {count} | Target: {target_total} | New: {count - start_count}/{num_images}"
                cv2.putText(preview_frame, status_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                if collecting:
                    cv2.putText(preview_frame, "COLLECTING MODE ON", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    if hand_detected:
                        cv2.putText(preview_frame, "Press 'C' or SPACE to save!", (10, 90),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    else:
                        cv2.putText(preview_frame, "Waiting for hand detection...", (10, 90),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                else:
                    cv2.putText(preview_frame, "Press 's' to start collection", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                if hand_detected:
                    cv2.putText(preview_frame, "Hand detected - READY", (10, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    # Show bounding box info
                    cv2.putText(preview_frame, f"Box: {x_max - x_min}x{y_max - y_min}", (10, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                else:
                    cv2.putText(preview_frame, "No hand detected", (10, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # Display preview window
                cv2.imshow('Data Collection Preview', preview_frame)

                # Keyboard controls
                key = cv2.waitKey(1) & 0xFF
                current_time = time.time()

                if key == ord('s'):
                    collecting = True
                    print("Started collection mode")

                elif key == ord(' ') and collecting and hand_detected:
                    # Auto-capture mode with time interval
                    if current_time - last_save_time > save_interval:
                        print(f"Attempting to save image {count + 1}...")
                        print(f"Hand region: ({x_min},{y_min}) to ({x_max},{y_max})")
                        if self.save_hand_image(original_frame, gesture_path, gesture_name, count,
                                                x_min, y_min, x_max, y_max):
                            count += 1
                            last_save_time = current_time
                            new_images_count = count - start_count
                            print(f"✓ Auto-saved image {count} (new: {new_images_count}/{num_images})")

                            if new_images_count >= num_images:
                                print(
                                    f"Data collection complete! Collected {new_images_count} new '{gesture_name}' images")
                                print(f"Total images for '{gesture_name}': {count}")
                                break
                        else:
                            print("✗ Failed to save image")

                elif key == ord('c') and collecting and hand_detected:
                    # Manual capture
                    print(f"Attempting to save image {count + 1}...")
                    print(f"Hand region: ({x_min},{y_min}) to ({x_max},{y_max})")
                    if self.save_hand_image(original_frame, gesture_path, gesture_name, count,
                                            x_min, y_min, x_max, y_max):
                        count += 1
                        new_images_count = count - start_count
                        print(f"✓ Saved image {count} (new: {new_images_count}/{num_images})")

                        if new_images_count >= num_images:
                            print(f"Data collection complete! Collected {new_images_count} new '{gesture_name}' images")
                            print(f"Total images for '{gesture_name}': {count}")
                            break
                    else:
                        print("✗ Failed to save image")

                elif key == ord('c') and collecting and not hand_detected:
                    print("Cannot save: No hand detected!")

                elif key == ord(' ') and collecting and not hand_detected:
                    print("Cannot auto-save: No hand detected!")

                elif key == ord('c') and not collecting:
                    print("Cannot save: Collection mode not started! Press 's' first.")

                elif key == ord(' ') and not collecting:
                    print("Cannot auto-save: Collection mode not started! Press 's' first.")

                elif key == ord('q'):
                    print("Collection stopped by user")
                    break

        except Exception as e:
            print(f"Error during data collection: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()

        new_images_collected = count - start_count
        print(f"\nSession complete! Collected {new_images_collected} new images")
        print(f"Total images for '{gesture_name}': {count}")
        return new_images_collected

    def save_hand_image(self, original_frame, gesture_path, gesture_name, count, x_min, y_min, x_max, y_max):
        """
        Save hand region image

        Returns:
            bool: True if image saved successfully, False otherwise
        """
        try:
            # Check if bounding box is valid
            if x_max <= x_min or y_max <= y_min:
                print(f"Invalid bounding box: ({x_min},{y_min}) to ({x_max},{y_max})")
                return False

            # Check if bounding box is within frame
            h, w = original_frame.shape[:2]
            if x_min < 0 or y_min < 0 or x_max > w or y_max > h:
                print(f"Bounding box outside frame bounds: frame={w}x{h}, box=({x_min},{y_min})-({x_max},{y_max})")
                # Clip to frame bounds
                x_min, y_min = max(0, x_min), max(0, y_min)
                x_max, y_max = min(w, x_max), min(h, y_max)
                print(f"Clipped to: ({x_min},{y_min})-({x_max},{y_max})")

            # Crop hand region from original image
            hand_region = original_frame[y_min:y_max, x_min:x_max]

            if hand_region.size == 0:
                print("Empty hand region after cropping")
                return False

            print(f"Cropped region size: {hand_region.shape}")

            # Resize image to uniform size
            hand_region_resized = cv2.resize(hand_region, (224, 224))

            # Create image path
            image_path = os.path.join(gesture_path, f"{gesture_name}_{count:04d}.jpg")
            print(f"Saving to: {image_path}")

            # Check if directory exists
            if not os.path.exists(gesture_path):
                print(f"Creating directory: {gesture_path}")
                os.makedirs(gesture_path, exist_ok=True)

            # Save image
            success = cv2.imwrite(image_path, hand_region_resized)

            if not success:
                print(f"cv2.imwrite failed for {image_path}")
                return False

            # Verify file was created
            if os.path.exists(image_path):
                file_size = os.path.getsize(image_path)
                print(f"Image saved successfully, size: {file_size} bytes")
                return True
            else:
                print(f"File was not created: {image_path}")
                return False

        except Exception as e:
            print(f"Error saving image: {e}")
            import traceback
            traceback.print_exc()
            return False

    def create_dataset_full_frame(self, gesture_name, num_images=1200):
        """
        Create dataset - save full frame images

        Args:
            gesture_name: Gesture name
            num_images: Number of images to collect
        """
        gesture_path = os.path.join(self.data_path + "_full", gesture_name)
        if not os.path.exists(gesture_path):
            os.makedirs(gesture_path)

        # Check existing images and start counting from there
        existing_files = [f for f in os.listdir(gesture_path) if
                          f.endswith('.jpg') and f.startswith(f"{gesture_name}_full")]
        start_count = len(existing_files)
        print(f"Found {start_count} existing full frame images for gesture '{gesture_name}'")
        print(f"Will start counting from {start_count}")

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: Could not open camera")
            return 0

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        count = start_count  # Start from existing count
        collecting = False
        last_save_time = 0
        save_interval = 0.1
        target_total = start_count + num_images  # Total target including existing

        print(f"Starting full frame dataset creation for gesture '{gesture_name}'")
        print(f"Target: collect {num_images} new images (total will be {target_total})")
        print("Controls:")
        print("  's' - Start collection")
        print("  'c' - Capture image")
        print("  'q' - Quit")
        print("  SPACE - Auto-capture mode")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame from camera")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb_frame)

                preview_frame = frame.copy()
                hand_detected = False

                if results.multi_hand_landmarks:
                    hand_detected = True
                    for hand_landmarks in results.multi_hand_landmarks:
                        self.mp_draw.draw_landmarks(
                            preview_frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                # Display status information
                status_text = f"Gesture: {gesture_name} | Current: {count} | Target: {target_total} | New: {count - start_count}/{num_images}"
                cv2.putText(preview_frame, status_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                if collecting:
                    cv2.putText(preview_frame, "COLLECTING MODE ON", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    if hand_detected:
                        cv2.putText(preview_frame, "Press 'C' or SPACE to save!", (10, 90),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    else:
                        cv2.putText(preview_frame, "Waiting for hand detection...", (10, 90),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                else:
                    cv2.putText(preview_frame, "Press 's' to start collection", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                if hand_detected:
                    cv2.putText(preview_frame, "Hand detected - READY", (10, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(preview_frame, "No hand detected", (10, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                cv2.imshow('Full Frame Data Collection', preview_frame)

                key = cv2.waitKey(1) & 0xFF
                current_time = time.time()

                if key == ord('s'):
                    collecting = True
                    print("Started collection mode")

                elif key == ord(' ') and collecting and hand_detected:
                    if current_time - last_save_time > save_interval:
                        image_path = os.path.join(gesture_path, f"{gesture_name}_full_{count:04d}.jpg")
                        if cv2.imwrite(image_path, frame):
                            count += 1
                            last_save_time = current_time
                            new_images_count = count - start_count
                            print(f"Auto-saved full image {count} (new: {new_images_count}/{num_images})")

                            if new_images_count >= num_images:
                                print(f"Full image data collection complete! Collected {new_images_count} new images")
                                print(f"Total full images for '{gesture_name}': {count}")
                                break

                elif key == ord('c') and collecting and hand_detected:
                    # Save full original image
                    image_path = os.path.join(gesture_path, f"{gesture_name}_full_{count:04d}.jpg")
                    if cv2.imwrite(image_path, frame):
                        count += 1
                        new_images_count = count - start_count
                        print(f"Saved full image {count} (new: {new_images_count}/{num_images})")

                        if new_images_count >= num_images:
                            print(f"Full image data collection complete! Collected {new_images_count} new images")
                            print(f"Total full images for '{gesture_name}': {count}")
                            break
                    else:
                        print(f"Failed to save image {image_path}")

                elif key == ord('c') and collecting and not hand_detected:
                    print("Cannot save: No hand detected!")

                elif key == ord(' ') and collecting and not hand_detected:
                    print("Cannot auto-save: No hand detected!")

                elif key == ord('c') and not collecting:
                    print("Cannot save: Collection mode not started! Press 's' first.")

                elif key == ord(' ') and not collecting:
                    print("Cannot auto-save: Collection mode not started! Press 's' first.")

                elif key == ord('q'):
                    print("Collection stopped by user")
                    break

        except Exception as e:
            print(f"Error during data collection: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()

        new_images_collected = count - start_count
        print(f"\nSession complete! Collected {new_images_collected} new full frame images")
        print(f"Total full frame images for '{gesture_name}': {count}")
        return new_images_collected

    def test_camera_and_detection(self):
        """Test camera and hand detection functionality"""
        print("\n=== Testing Camera and Hand Detection ===")
        print("This will test if your camera and MediaPipe hand detection work properly.")
        print("Press 'q' to quit test mode")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ ERROR: Could not open camera")
            return

        print("✅ Camera opened successfully")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        hand_detection_count = 0
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ ERROR: Could not read frame from camera")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)

            frame_count += 1
            hand_detected = False

            if results.multi_hand_landmarks:
                hand_detected = True
                hand_detection_count += 1
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

            # Display test information
            cv2.putText(frame, "=== TEST MODE ===", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Frames processed: {frame_count}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Hand detections: {hand_detection_count}", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if hand_detected:
                cv2.putText(frame, "✅ Hand detected!", (10, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "❌ No hand detected", (10, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.putText(frame, "Press 'q' to quit test", (10, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow('Camera and Hand Detection Test', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        # Test results
        detection_rate = (hand_detection_count / frame_count * 100) if frame_count > 0 else 0
        print(f"\n=== Test Results ===")
        print(f"Total frames: {frame_count}")
        print(f"Hand detections: {hand_detection_count}")
        print(f"Detection rate: {detection_rate:.1f}%")

        if detection_rate > 50:
            print("✅ Hand detection working well!")
        elif detection_rate > 20:
            print("⚠️  Hand detection working but may be unstable")
        else:
            print("❌ Hand detection having issues - check lighting and hand position")

        input("\nPress Enter to return to main menu...")


def main():
    """Main function"""
    dataset_creator = CreateDatasetOriginal()

    # Supported guitar chords
    chords = ['A', 'B', 'C', 'D', 'E', 'F', 'G']

    print("=== Guitar Chord Dataset Creation Tool (Original Image Version) ===")
    print("Supported chords:", chords)
    print("\nSelect mode:")
    print("1. Save cropped hand region original images")
    print("2. Save full frame original images")

    try:
        mode = input("Please select mode (1 or 2): ").strip()

        gesture_name = input("Please enter gesture name to collect: ").strip().upper()

        if gesture_name not in chords:
            print(f"Warning: '{gesture_name}' is not in predefined chord list, but can continue")

        num_images_input = input("Please enter number of NEW images to collect (default 1200): ").strip()
        num_images = int(num_images_input) if num_images_input else 1200

        if mode == "1":
            collected = dataset_creator.create_dataset(gesture_name, num_images)
        elif mode == "2":
            collected = dataset_creator.create_dataset_full_frame(gesture_name, num_images)
        else:
            print("Invalid mode selection")
            return

        print(f"\nData collection session completed!")
        print(f"New images collected: {collected}")

    except KeyboardInterrupt:
        print("\nUser interrupted the data collection process")
    except ValueError as e:
        print(f"Invalid input: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()