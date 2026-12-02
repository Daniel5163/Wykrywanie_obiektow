import subprocess
import threading
import queue
import os
import wave
import numpy as np
import sounddevice as sd
import sys

os.environ["ESPEAK_DATA_PATH"] = r"C:\espeak-ng-data"
class SpeechOutput:

    def __init__(self, speaking_event):

        self.speaking_event = speaking_event

        self.queue = queue.Queue()

        self.running = True

        self.voice_model = os.path.join(
            "voices",
            "pl_PL-gosia-medium.onnx"
        )

        self.thread = threading.Thread(
            target=self.worker,
            daemon=True
        )

        self.thread.start()

    def speak(self, text):

        self.queue.put(text)

    def worker(self):

        while self.running:

            text = self.queue.get()

            if text is None:
                break

            try:

                if not os.path.exists(self.voice_model):

                    print("Nie znaleziono modelu głosu Piper!")
                    continue

                self.speaking_event.set()

                output_file = "response.wav"

                # Generowanie mowy
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "piper",
                        "-m",
                        self.voice_model,
                        "-f",
                        output_file
                    ],
                    input=text,
                    text=True,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE
                )

                # Odczyt wygenerowanego WAV
                with wave.open(output_file, "rb") as wav:

                    sample_rate = wav.getframerate()
                    channels = wav.getnchannels()

                    frames = wav.readframes(
                        wav.getnframes()
                    )

                    audio = np.frombuffer(
                        frames,
                        dtype=np.int16
                    )

                    if channels > 1:
                        audio = audio.reshape(-1, channels)

                # Odtwarzanie głosu
                sd.play(
                    audio,
                    sample_rate
                )

                sd.wait()
            except Exception as error:
                print("Błąd syntezy mowy:", error)

                if hasattr(error, "stderr") and error.stderr:
                    print("SZCZEGÓŁY PIPERA:")
                    print(error.stderr)

            finally:

                self.speaking_event.clear()

    def stop(self):

        self.running = False

        self.queue.put(None)