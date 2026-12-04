import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import comtypes.client

speaker = comtypes.client.CreateObject("SAPI.SpVoice")

def speak(text):
    speaker.Speak(text, 1)


path = 'ImagesAttendance'
categories = ["Master", "Friends", "Teachers", "Guests"]

for c in categories:
    os.makedirs(os.path.join(path, c), exist_ok=True)

images = []
classNames = []
classCategories = []

for category in categories:
    category_path = os.path.join(path, category)
    for file in os.listdir(category_path):
        if file.lower().endswith(('.jpg', '.png')):
            img = cv2.imread(os.path.join(category_path, file))
            if img is not None:
                images.append(img)
                classNames.append(os.path.splitext(file)[0])
                classCategories.append(category)

def findEncodings(images, names, cats):
    encodeList = []
    validNames = []
    validCats = []
    for img, name, cat in zip(images, names, cats):
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(rgb_img)
        if len(encodes) > 0:
            encodeList.append(encodes[0])
            validNames.append(name)
            validCats.append(cat)
        else:
            print(f"[WARNING] No face found in stored image: {name}, skipping.")
    return encodeList, validNames, validCats

encodeListKnown, classNames, classCategories = findEncodings(images, classNames, classCategories)
print(f"Encodings completed. Total valid known faces: {len(encodeListKnown)}")


marked_names = set()
last_spoken_time = {}
COOLDOWN = 15

def markAttendance(name, category):
    now = datetime.now()
    minute = now.minute

    session_start = (minute // 15) * 15
    session_end = session_start + 15
    hour_end = now.hour
    if session_end >= 60:
        session_end -= 60
        hour_end = (now.hour + 1) % 24

    session_label = f"{now.hour:02d}:{session_start:02d}-{hour_end:02d}:{session_end:02d}"
    print(f"Session active: {session_label}")

    if not os.path.exists("Attendance.csv"):
        with open("Attendance.csv", "w") as f:
            f.write("Name,Category,Time,Session\n")

    with open("Attendance.csv", "r+") as f:
        lines = f.readlines()
        names_sessions = [(line.strip().split(',')[0], line.strip().split(',')[3])
                          for line in lines if line.strip() and len(line.strip().split(',')) == 4]

        if (name, session_label) not in names_sessions:
            dtString = now.strftime('%H:%M:%S')
            f.writelines(f"{name},{category},{dtString},{session_label}\n")
            print(f"Attendance marked for {name} ({category}) in {session_label}")

            if name not in marked_names:
                speak(f"Hello {name}, welcome!")
                marked_names.add(name)
                last_spoken_time[name] = now
        else:
            print(f"{name} already marked in {session_label}")

            last_time = last_spoken_time.get(name)
            if not last_time or (now - last_time).seconds > COOLDOWN:
                speak(f"{name}, how did you like the exhibition?")
                last_spoken_time[name] = now

MASTER_PASSWORD = "Keju"

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    clean_frame = frame.copy()
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_small_frame)
    max_faces = 2
    face_locations = face_locations[:max_faces]
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for encodeFace, faceLoc in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace, tolerance=0.5)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        name, category = "Unknown", "Unknown"

        if len(faceDis) > 0:
            matchIndex = np.argmin(faceDis)
            if matches[matchIndex] and faceDis[matchIndex] < 0.5:
                name = classNames[matchIndex].upper()
                category = classCategories[matchIndex]
                markAttendance(name, category)

        y1, x2, y2, x1 = faceLoc
        y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        if name == "Unknown":            label = name
        else:
            if category.upper() == "MASTER":
                label = category
            else:
                label = f"{name} ({category})"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_COMPLEX, 1, 2)

        face_center_x = (x1 + x2) // 2

        new_x1 = max(0, face_center_x - (text_w // 2) - 6)
        new_x2 = new_x1 + text_w + 12

        cv2.rectangle(frame, (new_x1, y2 - text_h - 10), (new_x2, y2), color, cv2.FILLED)

        cv2.putText(frame, label, (new_x1 + 6, y2 - 6),
                    cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Webcam", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == 32:  # SPACE
        if len(face_locations) == 0:
            print("No face detected! Try again.")
        else:
            encode_new = face_encodings[0]
            (y1, x2, y2, x1) = face_locations[0]
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4

            pad = 20
            y1, y2 = max(0, y1 - pad), min(clean_frame.shape[0], y2 + pad)
            x1, x2 = max(0, x1 - pad), min(clean_frame.shape[1], x2 + pad)

            face_crop = clean_frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                print("[ERROR] Cropped face is empty. Try again.")
                continue

            matches_existing = face_recognition.compare_faces(encodeListKnown, encode_new, tolerance=0.5)
            if True in matches_existing:
                print("Face already registered!")

                match_index = matches_existing.index(True)
                existing_name = classNames[match_index]
                existing_category = classCategories[match_index]
                category_path = os.path.join(path, existing_category)

                existing_file = None
                for f in os.listdir(category_path):
                    if os.path.splitext(f)[0] == existing_name:
                        existing_file = os.path.join(category_path, f)
                        break

                print(f"Matched with: {existing_name} ({existing_category})")
                speak(f"{existing_name}, you are already registered.")

                while True:
                    print("\nOptions:")
                    print("1. Rename (rename the existing file)")
                    print("2. Delete existing and replace with this new face")
                    print("3. Cancel")

                    choice = input("Enter choice (1-3): ").strip()

                    if choice == "1":
                        while True:
                            new_name = input("Enter new name: ").strip()
                            if not new_name:
                                print("[ERROR] Name cannot be empty.")
                                continue
                            if new_name in classNames:
                                print(f"[ERROR] The name '{new_name}' already exists. Choose a different one.")
                                continue
                            break

                        if existing_file and os.path.exists(existing_file):
                            ext = os.path.splitext(existing_file)[1]
                        else:
                            ext = ".jpg"

                        new_path = os.path.join(category_path, f"{new_name}{ext}")

                        try:
                            if existing_file and os.path.exists(existing_file):
                                os.rename(existing_file, new_path)
                                print(f"[INFO] Renamed {existing_file} -> {new_path}")
                            else:
                                cv2.imwrite(new_path, face_crop)
                                print(f"[WARN] Existing file not found; saved new image as {new_path}")

                            classNames[match_index] = new_name

                            if os.path.exists("Attendance.csv"):
                                with open("Attendance.csv", "r") as f:
                                    lines = f.readlines()
                                with open("Attendance.csv", "w") as f:
                                    for line in lines:
                                        if not line.strip():
                                            continue
                                        parts = line.strip().split(",")
                                        if len(parts) >= 4 and parts[0] == existing_name:
                                            parts[0] = new_name
                                            f.write(",".join(parts) + "\n")
                                        else:
                                            f.write(line)
                            speak(f"Renamed {existing_name} to {new_name}.")
                            print(f"[INFO] Renamed {existing_name} -> {new_name} (in memory and CSV).")
                        except Exception as e:
                            print(f"[ERROR] Rename failed: {e}")
                        break

                    elif choice == "2":
                        if not existing_file or not os.path.exists(existing_file):
                            save_path = os.path.join(category_path, f"{existing_name}.jpg")
                            try:
                                cv2.imwrite(save_path, face_crop)
                                encodeListKnown[match_index] = encode_new
                                print(f"[INFO] Existing file missing; saved new image as {save_path}")
                                speak(f"Updated face for {existing_name}.")
                            except Exception as e:
                                print(f"[ERROR] Could not save new image: {e}")
                            break

                        confirm = input(
                            f"Are you sure you want to delete and replace '{existing_file}'? (y/n): ").strip().lower()
                        if confirm != "y":
                            print("[INFO] Delete & replace cancelled.")
                            break

                        try:
                            os.remove(existing_file)
                            cv2.imwrite(existing_file, face_crop)
                            encodeListKnown[match_index] = encode_new
                            print(f"[INFO] Replaced {existing_file} with new face image.")
                            speak(f"Replaced face for {existing_name}.")
                        except Exception as e:
                            print(f"[ERROR] Could not replace face: {e}")
                        break

                    elif choice == "3":  # Cancel
                        print("[INFO] Operation cancelled. No changes made.")
                        break

                    else:
                        print("[ERROR] Invalid input! Enter 1, 2, or 3.")
            else:
                while True:
                    name = input("Enter your name: ").strip()
                    if not name:
                        print("[ERROR] Name cannot be empty.")
                        continue
                    if name in classNames:
                        print(f"[ERROR] The name '{name}' already exists. Choose a different one.")
                        continue
                    break

                print("Select a category:")
                for i, c in enumerate(categories):
                    print(f"{i}. {c}")

                while True:
                    try:
                        choice = int(input("Enter choice (0-3): "))
                        speak("Enter Choice!")
                        if choice not in [0, 1, 2, 3]:
                            print("Invalid choice! Enter 0, 1, 2, or 3.")
                            speak("Please enter valid Option!")
                            continue
                        category = categories[choice]

                        if category == "Master":
                            for i in range(3):
                                pwd = input("Enter master password: ")
                                if pwd == MASTER_PASSWORD:
                                    print("\nPassword accepted.")
                                    break
                                else:
                                    print(f"\n {i+1}. Wrong password! Try again.")
                                    speak("Wrong! Enter Correct Password!")
                        break
                    except ValueError:
                        print("Invalid input! Must be a number (0-3).")

                category_path = os.path.join(path, category)
                filename = os.path.join(category_path, f"{name}.jpg")

                if os.path.exists(filename):
                    print(f"[ERROR] The name '{name}' already exists in {category}.")
                    continue

                cv2.imwrite(filename, face_crop)
                print(f"Saved new user: {filename}")

                encodeListKnown.append(encode_new)
                classNames.append(name)
                classCategories.append(category)

cap.release()
cv2.destroyAllWindows()