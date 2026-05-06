import cv2
import sqlite3
import time
from send_mail import send_alert

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")
face_detector = cv2.CascadeClassifier('haarcascade_frontalface.xml')

sender_acc = input("Enter Sender Account Number: ")
receiver_acc = input("Enter Receiver Account Number: ")
amount = input("Enter Amount: ")

conn = sqlite3.connect('database.db')
cursor = conn.cursor()
cursor.execute("SELECT id, email FROM users WHERE account_no=?", (sender_acc,))
user = cursor.fetchone()

if not user:
    print("Sender account not found")
    exit()

user_id, email = user

cam = cv2.VideoCapture(0)
start_time = time.time()
recognized = False

while time.time() - start_time < 60:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        id_, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if id_ == user_id and confidence < 60:
            recognized = True
            break

    cv2.imshow("Verifying Face", img)
    if recognized or cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()

if recognized:
    print("Transaction Successful")
else:
    print("Transaction Failed")
    send_alert(email)
