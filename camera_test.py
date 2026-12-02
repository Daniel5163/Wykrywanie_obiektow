
import cv2

cameras = [
    (0, cv2.CAP_MSMF),
    (1, cv2.CAP_MSMF),
    (0, cv2.CAP_DSHOW)
]

current = 0
camera = None


def open_camera(index):

    global camera

    if camera is not None:
        camera.release()

    camera_index, backend = cameras[index]

    print(f"Uruchamiam kamerę {camera_index}")

    camera = cv2.VideoCapture(
        camera_index,
        backend
    )

    if not camera.isOpened():
        print("Nie można otworzyć kamery.")
        return False

    return True


open_camera(current)

while True:

    if camera is None or not camera.isOpened():
        break

    success, frame = camera.read()

    if success and frame is not None:

        cv2.imshow("Test DroidCam", frame)

    else:

        print("Brak obrazu!")

    key = cv2.waitKey(1) & 0xFF

    # Następna kamera
    if key == ord('n'):

        current = (current + 1) % len(cameras)
        open_camera(current)

    # Wyjście
    elif key == ord('q'):
        break

if camera is not None:
    camera.release()

cv2.destroyAllWindows()
