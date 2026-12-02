import cv2

from ultralytics import YOLO


class CameraDetector:

    def __init__(self):

        print("Ładowanie YOLO11n...")

        self.model = YOLO("yolo11n.pt")

        self.camera = cv2.VideoCapture(1)

        if not self.camera.isOpened():

            raise RuntimeError(
                "Nie można uruchomić kamery!"
            )

        print("YOLO11n gotowy.")
        print("Kamera uruchomiona.")

    def detect(self, target_class=None):

        success, frame = self.camera.read()

        if not success:
            return None, False

        class_id = None

        # Ustalenie identyfikatora szukanej klasy
        if target_class is not None:

            for key, value in self.model.names.items():

                if value == target_class:

                    class_id = int(key)
                    break

        if target_class is not None and class_id is None:

            return frame, False

        # Wykrywanie obiektów
        results = self.model(
            frame,
            conf=0.45,
            imgsz=640,
            classes=[class_id] if class_id is not None else None,
            verbose=False
        )

        annotated_frame = results[0].plot()

        found = len(results[0].boxes) > 0

        return annotated_frame, found

    def release(self):

        self.camera.release()

        cv2.destroyAllWindows()