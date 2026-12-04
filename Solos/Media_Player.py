import cv2
import mediapipe as mp
import pygame
import time as pytime
pygame.mixer.init()  # Initialize the mixer
pygame.mixer.init()
clock = pygame.time.Clock()  # <--- Place this here

import os

# Path to your folder on the Desktop
folder_path = os.path.expanduser(r"C:\Users\665\Desktop\Goated")

# List to store mp3 file names
songs = []

# Iterate through all files in the folder
for filename in os.listdir(folder_path):
    if filename.endswith(".mp3"):
        (songs.append(filename))

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5, max_num_hands=1)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

start_time_playing = None
start_time_pause = None
start_time_next = None
start_time_prev = None
start_time_begin = None


ps = False

def count_fingers(landmarks):
    finger_count = [0, 0, 0, 0, 0]

    if (landmarks[6].y > landmarks[8].y):
        finger_count[1] = 1

    if (landmarks[10].y > landmarks[12].y):
        finger_count[2] = 1

    if (landmarks[14].y > landmarks[16].y):
        finger_count[3] = 1

    if (landmarks[18].y > landmarks[20].y):
        finger_count[4] = 1

    if (landmarks[2].y > landmarks[4].y):
        finger_count[0] = 1

    return finger_count

counter = 0

pygame.mixer.music.load('C:/Users/665/Desktop/Goated/' + songs[counter])
pygame.mixer.music.play()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            finger_count = count_fingers(hand_landmarks.landmark)
            if (finger_count[1] == 0 and finger_count[2] == 0 and finger_count[3] == 0 and finger_count[4] == 0):
                if start_time_pause is None:
                    start_time_pause = pytime.time()
                elif pytime.time() - start_time_pause > 2:
                    start_time_pause = None
                    if pygame.mixer.music.get_busy():
                        pygame.mixer.music.pause()
                        ps = True
                        cv2.waitKey(2)

            if (finger_count[1] == 1 and finger_count[2] == 1 and finger_count[3] == 1 and finger_count[4] == 1):
                if start_time_playing is None:
                    start_time_playing = pytime.time()
                elif pytime.time() - start_time_playing > 2:
                    start_time_playing = None
                    pygame.mixer.music.unpause()
            if (finger_count[1] == 1 and finger_count[2] == 0 and finger_count[3] == 0 and finger_count[4] == 0):
                if start_time_next is None:
                    start_time_next = pytime.time()
                elif pytime.time() - start_time_next > 2:
                    start_time_next = None
                    counter = (counter + 1) % len(songs)
                    pygame.mixer.music.load(
                        'C:/Users/665/Desktop/Goated/'+songs[counter])  # Load the song
                    pygame.mixer.music.play()  # Play the song
            if (finger_count[1] == 1 and finger_count[2] == 1 and finger_count[3] == 0 and finger_count[4] == 0):
                if start_time_prev is None:
                    start_time_prev = pytime.time()
                elif pytime.time() - start_time_prev > 2:
                    start_time_prev = None
                    counter = (counter - 1) % len(songs)
                    pygame.mixer.music.load(
                        'C:/Users/665/Desktop/Goated/'+songs[counter])  # Load the song
                    pygame.mixer.music.play()  # Play the song
            if (finger_count[1] == 1 and finger_count[2] == 1 and finger_count[3] == 1 and finger_count[4] == 0):
                if start_time_begin is None:
                    start_time_begin = pytime.time()
                elif pytime.time() - start_time_next > 2:
                    start_time_begin = None
                    pygame.mixer.music.load(
                        'C:/Users/665/Desktop/Goated/'+songs[counter])  # Load the song
                    pygame.mixer.music.play()  # Play the song

            cv2.putText(frame, f'Fingers lifted: {finger_count}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow("Hand Tracking", frame)
    clock.tick(55);
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
pygame.quit()