import cv2
from datetime import datetime
from db_config import get_connection

# ---------------- LOAD TRAINED MODEL ----------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

# ---------------- FACE DETECTOR ----------------
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- ID TO NAME MAP ----------------
names = {
    1: "Saniya Khan",
    2: "Khushi Harde",
    3: "Pooja Khichi",
    4: "Animesh Yadav",
    5: "Aarav Sharma",
    6: "Ananya Verma",
    7: "Rohit Mehta",
    8: "Neha Singh",
    9: "Aditya Patel",
    10: "Kritika Jain",
    11: "Rahul Gupta",
    12: "Sneha Mishra",
    13: "Aman Tiwari",
    14: "Priya Malhotra",
    15: "Vikas Chauhan",
    16: "Nidhi Agarwal",
    17: "Sahil Khan",
    18: "Pallavi Joshi",
    19: "Mohit Bansal",
    20: "Riya Saxena",
    21: "Arjun Nair",
    22: "Simran Kaur",
    23: "Kunal Arora",
    24: "Shreya Iyer",
    25: "Yash Choudhary",
    26: "Isha Pandey",
    27: "Manish Rathore",
    28: "Aditi Kulkarni",
    29: "Harsh Vardhan",
    30: "Tanvi Deshpande",
    31: "Naveen Kumar",
    32: "Pooja Solanki",
    33: "Akash Tripathi",
    34: "Meenal Goyal",
    35: "Deepak Soni",
    36: "Rashmi Yadav",
    37: "Abhishek Mishra",
    38: "Rohini Kulkarni",
    39: "Saurabh Jain",
    40: "Kavita Patel",
    41: "Nitin Sharma",
    42: "Swati Choudhary",
    43: "Prakash Verma",
    44: "Anjali Saxena"
}

# ---------------- CAMERA ----------------
cam = cv2.VideoCapture(0)
font = cv2.FONT_HERSHEY_SIMPLEX
marked = set()

print("📷 Camera started... Looking for faces")

# ---------------- RECOGNITION LOOP ----------------
while True:
    ret, img = cam.read()
    if not ret:
        print("❌ Camera not working")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces:
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        print("Predicted ID:", id, "Confidence:", confidence)

        if confidence < 100 and id in names and id not in marked:
            name = names[id]

            # --------- DATE & TIME ----------
            date_now = datetime.now().strftime("%Y-%m-%d")
            time_now = datetime.now().strftime("%H:%M:%S")

            # --------- MYSQL CONNECTION ----------
            conn = get_connection()
            cursor = conn.cursor()

            # --------- CHECK DUPLICATE (IMPORTANT) ----------
            cursor.execute(
                "SELECT * FROM attendance WHERE student_id=%s AND date=%s",
                (id, date_now)
            )

            already_marked = cursor.fetchone()

            if already_marked:
                print("⚠ Attendance already marked for today")
            else:
                cursor.execute(
                    "INSERT INTO attendance (student_id, student_name, date, time) VALUES (%s, %s, %s, %s)",
                    (id, name, date_now, time_now)
                )
                conn.commit()
                print("✅ Attendance stored in MySQL")

            # --------- CLOSE CONNECTION ----------
            conn.close()
            marked.add(id)

            # --------- DISPLAY NAME ----------
            cv2.putText(
                img,
                f"ID: {id}  Name: {name}",
                (x, y - 10),
                font,
                0.8,
                (0, 255, 0),
                2
            )

            cam.release()
            cv2.destroyAllWindows()
            exit()

        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.imshow("Face Recognition Attendance System", img)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
