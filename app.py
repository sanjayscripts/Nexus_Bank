from flask import Flask, render_template, request
import sqlite3
import os
import cv2
import time
import smtplib
from email.mime.text import MIMEText

import math
import numpy as np

app = Flask(__name__)

# ---------------- DATABASE ----------------
def get_db():
    return sqlite3.connect("database.db")

# ---------------- EMAIL ALERT ----------------
def send_alert(email):
    try:
        msg = MIMEText("Unauthorized transaction attempt detected.")
        msg["Subject"] = "Bank Alert"
        msg["From"] = "3techenterprise@gmail.com"
        msg["To"] = email

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login("3techenterprise@gmail.com", "kynzaohikiwzqeap")
        server.send_message(msg)
        server.quit()
    except:
        print("Email alert failed due to network restriction")

# ---------------- AUTO TRAIN ----------------
def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    dataset_path = "dataset"
    faces = []
    ids = []

    if not os.path.exists(dataset_path):
        return

    for folder in os.listdir(dataset_path):
        if not folder.startswith("user_"):
            continue

        try:
            user_id = int(folder.split("_")[1])
        except ValueError:
            continue

        user_path = os.path.join(dataset_path, folder)
        for image in os.listdir(user_path):
            img_path = os.path.join(user_path, image)
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            faces.append(gray)
            ids.append(user_id)

    if len(faces) > 0:
        recognizer.train(faces, np.array(ids))
        recognizer.save("trainer.yml")
        print("Model trained successfully with new image data")
    else:
        if os.path.exists("trainer.yml"):
            os.remove("trainer.yml")
            print("All users deleted. trainer.yml removed.")

# ---------------- HOME ----------------
@app.route("/")
def index():
    return render_template("index.html")

# ---------------- REGISTER ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        acc = request.form["account"]
        email = request.form["email"]
        balance = float(request.form["balance"])

        db = get_db()
        cur = db.cursor()

        cur.execute("SELECT * FROM users WHERE account_no=?", (acc,))
        if cur.fetchone():
            return "<script>alert('Choose different account number');window.location='/register'</script>"

        cur.execute(
            "INSERT INTO users (name, account_no, email, balance) VALUES (?, ?, ?, ?)",
            (name, acc, email, balance)
        )
        user_id = cur.lastrowid
        db.commit()

        os.makedirs(f"dataset/user_{user_id}", exist_ok=True)

        cam = cv2.VideoCapture(0)
        face_detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        if face_detector.empty():
            raise IOError("Haar Cascade file not found")
        count = 0

        while count < 15:
            ret, img = cam.read()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                count += 1
                cv2.imwrite(
                    f"dataset/user_{user_id}/{count}.jpg",
                    gray[y:y+h, x:x+w]
                )
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

            cv2.imshow("Register Face", img)
            cv2.waitKey(1)

        cam.release()
        cv2.destroyAllWindows()

        train_model()

        return "<script>alert('User Registered Successfully');window.location='/'</script>"

    return render_template("register.html")

# ---------------- TRANSACTION ----------------


def _dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

@app.route("/transaction", methods=["GET", "POST"])
def transaction():
    if request.method == "POST":
        sender = request.form["sender"]
        receiver = request.form["receiver"]
        amount = float(request.form["amount"])

        db = get_db()
        cur = db.cursor()

        cur.execute("SELECT id, email, balance FROM users WHERE account_no=?", (sender,))
        sender_data = cur.fetchone()
        cur.execute("SELECT balance FROM users WHERE account_no=?", (receiver,))
        receiver_data = cur.fetchone()

        if not sender_data or not receiver_data:
            return render_template("result.html", msg="Invalid Account Number")

        user_id, email, sender_balance = sender_data

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read("trainer.yml")
        face_detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

        eye_cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_eye_tree_eyeglasses.xml"
        )
        eye_detector = cv2.CascadeClassifier(eye_cascade_path)

        cam = cv2.VideoCapture(0)
        start = time.time()
        success = False

        centers = []      
        lap_vals = []     
        PROMPT = "Look at camera, blink naturally"

        LAP_VAR_THRESHOLD = 40.0    
        MOVE_THRESHOLD = 12.0
        BLINK_REQUIRED = 2

        blink_count = 0
        eyes_were_open = False

        while time.time() - start < 60:
            ret, img = cam.read()
            if not ret:
                break

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, 1.3, 5)

            cv2.putText(img, PROMPT, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x,y), (x+w, y+h), (255,0,0), 2)

                cx, cy = x + w//2, y + h//2
                centers.append((cx, cy))
                if len(centers) > 30:    # keep last N
                    centers = centers[-30:]

                face_roi = gray[y:y+h, x:x+w]
                if face_roi.size == 0:
                    continue
                lap = cv2.Laplacian(face_roi, cv2.CV_64F).var()
                lap_vals.append(lap)
                if len(lap_vals) > 30:
                    lap_vals = lap_vals[-30:]

                # --- Eye blink detection ---
                roi_gray = gray[y:y+h, x:x+w]
                eyes = eye_detector.detectMultiScale(
                    roi_gray, scaleFactor=1.1, minNeighbors=5,
                    minSize=(int(w * 0.15), int(h * 0.15))
                )
                
                eyes_open_now = len(eyes) > 0  

                if eyes_open_now:
                    eyes_were_open = True
                else:
                    if eyes_were_open:
                        blink_count += 1
                        eyes_were_open = False 

                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(img, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0,255,0), 1)

                try:
                    id_, confidence = recognizer.predict(face_roi)
                except Exception:
                    continue

                max_disp = 0.0
                if len(centers) > 1:
                    ref = centers[0]
                    for p in centers:
                        d = _dist(p, ref)
                        if d > max_disp:
                            max_disp = d

                mean_lap = float(np.mean(lap_vals)) if lap_vals else 0.0
                moved_enough = max_disp >= MOVE_THRESHOLD
                sharp_enough = mean_lap >= LAP_VAR_THRESHOLD
                blinked_enough = blink_count >= BLINK_REQUIRED

                cv2.putText(img, f"lap:{mean_lap:.1f} move:{max_disp:.1f} blinks:{blink_count}/{BLINK_REQUIRED}",
                            (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                if id_ == user_id and confidence < 60 and moved_enough and sharp_enough and blinked_enough:
                    success = True
                    break

            cv2.imshow("Face Verification (press ESC to cancel)", img)
            if success or cv2.waitKey(1) == 27:
                break

        cam.release()
        cv2.destroyAllWindows()

        if success:
            if sender_balance < amount:
                return render_template("result.html", msg="Insufficient Balance")

            cur.execute("UPDATE users SET balance = balance - ? WHERE account_no=?",
                        (amount, sender))
            cur.execute("UPDATE users SET balance = balance + ? WHERE account_no=?",
                        (amount, receiver))
            db.commit()
            return render_template("result.html", msg="Transaction Successful")

        else:
            send_alert(email)
            return render_template("result.html", msg="Transaction Failed (Liveness check failed)")

    return render_template("transaction.html")


# ---------------- VIEW ACCOUNTS ----------------
@app.route("/accounts")
def accounts():
    db = get_db()
    cur = db.cursor()
    cur.execute("SELECT id, name, account_no, email, balance FROM users")
    users = cur.fetchall()
    return render_template("accounts.html", users=users)

# ---------------- DELETE ACCOUNT ----------------
@app.route("/delete/<int:id>")
def delete(id):
    db = get_db()
    cur = db.cursor()
    cur.execute("DELETE FROM users WHERE id=?", (id,))
    db.commit()

    import shutil
    dataset_path = f"dataset/user_{id}"
    if os.path.exists(dataset_path):
        try:
            shutil.rmtree(dataset_path)
        except Exception as e:
            print(f"Error removing dataset folder: {e}")

    train_model()

    return "<script>alert('Account Deleted');window.location='/accounts'</script>"

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
