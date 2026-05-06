import cv2
import sqlite3
import os

# Database setup
conn = sqlite3.connect('database.db')
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    account_no TEXT,
    email TEXT
)
""")
conn.commit()

# User input
name = input("Enter Name: ")
account_no = input("Enter Account Number: ")
email = input("Enter Email ID: ")

cursor.execute("INSERT INTO users (name, account_no, email) VALUES (?, ?, ?)",
               (name, account_no, email))
user_id = cursor.lastrowid
conn.commit()

# Create dataset folder
path = f"dataset/user_{user_id}"
os.makedirs(path, exist_ok=True)

# Face capture
cam = cv2.VideoCapture(0)
face_detector = cv2.CascadeClassifier('haarcascade_frontalface.xml')

count = 0
print("Capturing face images...")

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        cv2.imwrite(f"{path}/{count}.jpg", gray[y:y+h, x:x+w])
        cv2.rectangle(img, (x,y), (x+w,y+h), (255,0,0), 2)

    cv2.imshow('Register Face', img)

    if cv2.waitKey(1) == 27 or count >= 15:
        break

cam.release()
cv2.destroyAllWindows()
print("User registered successfully")
