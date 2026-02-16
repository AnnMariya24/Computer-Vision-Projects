import cv2
from deepface import DeepFace

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not opening")
    exit()

while True:
    ret, img = cap.read()
    if not ret:
        print("❌ Failed to capture frame")
        break

    try:
        # Emotion analysis
        results = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False)

        emotion = results[0]['dominant_emotion']

        cv2.putText(img, f'Emotion: {emotion}', (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    except Exception as e:
        print("DeepFace error:", e)

    cv2.imshow("Emotion Recognition", img)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
