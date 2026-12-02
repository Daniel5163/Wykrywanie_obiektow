
import cv2
import time
import queue
import threading

from camera import CameraDetector
from speech_recognition import SpeechRecognizer
from speech_output import SpeechOutput
from commands import recognize_command



def confirm_exit(command_queue, speech_output):

    speech_output.speak(
        "Czy na pewno chcesz zakończyć? Powiedz potwierdzam."
    )

    start_time = time.time()

    while time.time() - start_time < 6:

        try:

            answer = command_queue.get(timeout=0.2)
            answer = answer.lower().strip()

            if "potwierdzam" in answer:
                return True

            if "nie" in answer:
                return False

        except queue.Empty:
            continue

    return False


def main():

    print("================================")
    print(" MULTIMODALNY ASYSTENT")
    print("================================")

    command_queue = queue.Queue()

    speaking_event = threading.Event()

    speech_output = SpeechOutput(speaking_event)

    speech_recognizer = SpeechRecognizer(
        command_queue,
        speaking_event
    )

    camera = CameraDetector()

    target_class = None
    target_name = None

    search_start = 0

    found_announced = False
    not_found_announced = False

    running = True

    try:

        speech_output.speak(
            "Witaj. Asystent został uruchomiony."
        )

        time.sleep(0.5)

        speech_recognizer.start()

        print("\nAsystent jest gotowy.")
        print("Mów do mikrofonu lub naciśnij Q, aby wyjść.")

        while running:

            # Odbieranie wszystkich oczekujących poleceń
            while True:

                try:
                    recognized_text = command_queue.get_nowait()

                except queue.Empty:
                    break

                print("Otrzymano polecenie:", recognized_text)

                command = recognize_command(
                    recognized_text
                )

                print("Interpretacja polecenia:", command)

                if command is None:

                    print("Nie rozpoznano obsługiwanego polecenia.")
                    continue

                if command["action"] == "exit":

                    waiting_for_confirmation = True

                    speech_output.speak(
                        "Czy na pewno chcesz zakończyć? Powiedz potwierdzam."
                    )

                elif command["action"] == "confirm_exit":

                    if waiting_for_confirmation:
                        print("Potwierdzono zamknięcie.")
                        running = False

                elif command["action"] == "cancel_exit":

                    if waiting_for_confirmation:
                        print("Anulowano zamykanie.")
                        waiting_for_confirmation = False

                elif command["action"] == "all":

                    target_class = None
                    target_name = None

                    found_announced = False
                    not_found_announced = False

                    speech_output.speak(
                        "Wyświetlam wszystkie wykryte przedmioty."
                    )

                    print("Tryb wszystkich obiektów.")

                elif command["action"] == "search":

                    target_class = command["class"]
                    target_name = command["name"]

                    search_start = time.monotonic()

                    found_announced = False
                    not_found_announced = False

                    print("Wyszukiwanie:", target_name)

                    speech_output.speak(
                        "Szukam " + target_name
                    )

            if not running:
                break

            frame, found = camera.detect(target_class)

            if frame is None:

                print("Problem z obrazem z kamery.")
                break

            if target_class is not None:

                if found and not found_announced:

                    print("Znaleziono:", target_name)

                    speech_output.speak(
                        "Znalazłem " + target_name
                    )

                    found_announced = True

                elif (
                    not found
                    and not not_found_announced
                    and time.monotonic() - search_start >= 3
                ):

                    speech_output.speak(
                        "Nie widzę teraz " + target_name
                    )

                    not_found_announced = True

                status = "Szukam: " + target_name

                color = (
                    (0, 255, 0)
                    if found
                    else (0, 165, 255)
                )

                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "Tryb: wszystkie obiekty",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            cv2.imshow(
                "Multimodalny asystent - YOLO11n",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):

                running = False

    except KeyboardInterrupt:

        print("Przerwano działanie programu.")

    finally:

        print("Zatrzymywanie asystenta...")

        speech_recognizer.stop()

        speech_output.stop()

        camera.release()

        cv2.destroyAllWindows()

        print("Asystent został zamknięty.")


if __name__ == "__main__":

    main()
