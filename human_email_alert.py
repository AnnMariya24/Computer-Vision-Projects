import cv2
import smtplib
import ssl
from email.message import EmailMessage
import time

# ========== EMAIL SETTINGS ==========
EMAIL_SENDER = "nccnirmalacoy1@gmail.com"
EMAIL_PASSWORD = "iyzjeookzmblacks"
EMAIL_RECEIVER = "mariyaann406@gmail.com"

# ========== SEND EMAIL WITH PHOTO ==========
def send_email_with_image(image_path):
    msg = EmailMessage()
    msg['Subject'] = "⚠️ Human Detection Alert with Photo"
    msg['From'] = EMAIL_SENDER
    msg['To'] = EMAIL_RECEIVER
    msg.set_content("A human has been detected. See attached image.")

    # Attach image
    with open(image_path, 'rb') as f:
        file_data = f.read()
        msg.add_attachment(file_data, maintype='image', subtype='jpeg', filename='detected.jpg')

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as smtp:
        smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
        smtp.send_message(msg)
        print("📧 Email with photo sent!")

# ========== HUMAN DETECTOR ==========
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

cap = cv2.VideoCapture(0)

last_email_time = 0
cooldown = 30  # seconds between emails

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    # Detect humans
    boxes, weights = hog.detectMultiScale(frame, winStride=(8,8))

    human_detected = len(boxes) > 0

    for (x, y, w, h) in boxes:
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, "Human Detected", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # If human detected → capture & email
    if human_detected and (time.time() - last_email_time > cooldown):
        image_path = "detected.jpg"
        cv2.imwrite(image_path, frame)   # 📸 Save image
        send_email_with_image(image_path)
        last_email_time = time.time()

    cv2.imshow("Human Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
