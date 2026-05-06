import smtplib
from email.mime.text import MIMEText

def send_alert(email):
    msg = MIMEText("Unauthorized transaction attempt detected.")
    msg['Subject'] = "Bank Alert"
    msg['From'] = "yourgmail@gmail.com"
    msg['To'] = email

    server = smtplib.SMTP('smtp.gmail.com', 587)
    server.starttls()
    server.login("3techenterprise@gmail.com", "kynzaohikiwzqeap")
    server.send_message(msg)
    server.quit()
