
import sounddevice as sd
import numpy as np
import noisereduce as nr

import threading
import queue
import time

from collections import deque
from faster_whisper import WhisperModel


class SpeechRecognizer:

    def __init__(self, command_queue, speaking_event):

        self.command_queue = command_queue
        self.speaking_event = speaking_event

        self.running = False
        self.thread = None

        self.sample_rate = 16000
        self.chunk_duration = 0.25

        self.audio_queue = queue.Queue(maxsize=40)

        self.noise_level = 0.000015
        self.threshold = 0.00005

    def start(self):

        self.running = True

        self.thread = threading.Thread(
            target=self.listen,
            daemon=True
        )

        self.thread.start()

    def stop(self):

        self.running = False

        if self.thread is not None:
            self.thread.join(timeout=3)

    def microphone_callback(self, indata, frames, time_info, status):

        audio = indata[:, 0].copy()

        try:
            self.audio_queue.put_nowait(audio)

        except queue.Full:

            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(audio)

            except queue.Empty:
                pass

    def clear_audio_queue(self):

        while not self.audio_queue.empty():

            try:
                self.audio_queue.get_nowait()

            except queue.Empty:
                break

    def calibrate_microphone(self):

        print("\nKalibracja mikrofonu.")
        print("Przez chwilę nic nie mów...")

        measurements = []

        start_time = time.time()

        while self.running and time.time() - start_time < 2.0:

            try:

                audio = self.audio_queue.get(timeout=0.3)

                volume = np.sqrt(np.mean(audio ** 2))

                measurements.append(volume)

            except queue.Empty:
                continue

        if measurements:

            self.noise_level = float(np.median(measurements))

        self.threshold = max(
            0.00004,
            self.noise_level * 2.8
        )

        print(f"Poziom szumu: {self.noise_level:.6f}")
        print(f"Próg wykrywania głosu: {self.threshold:.6f}")

        self.clear_audio_queue()

    def transcribe_audio(self, model, audio_parts):

        if not audio_parts:
            return

        audio = np.concatenate(audio_parts).astype(np.float32)

        if len(audio) < int(self.sample_rate * 0.7):
            print("Nagranie jest zbyt krótkie.")
            return

        # Usunięcie składowej stałej
        audio = audio - np.mean(audio)

        rms_before = np.sqrt(np.mean(audio ** 2))

        print(f"Poziom nagrania: {rms_before:.6f}")

        if rms_before < 0.000025:
            print("Nagranie jest zbyt ciche.")
            return

        # Redukcja szumów wentylatorów
        try:

            audio = nr.reduce_noise(
                y=audio,
                sr=self.sample_rate,
                stationary=True,
                prop_decrease=0.8
            ).astype(np.float32)

        except Exception as error:

            print("Nie udało się zredukować szumów:", error)

        # Wzmocnienie nagrania
        rms = np.sqrt(np.mean(audio ** 2))

        if rms < 0.00001:
            print("Sygnał po redukcji szumów jest zbyt cichy.")
            return

        gain = min(30.0, 0.08 / rms)

        audio = audio * gain
        audio = np.clip(audio, -1.0, 1.0)

        print("Rozpoznawanie wypowiedzi...")

        try:

            segments, info = model.transcribe(
                audio,
                language="pl",
                beam_size=5,
                best_of=5,
                temperature=0,
                vad_filter=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.4,
                initial_prompt=(
                    "Krótkie polecenia głosowe po polsku. "
                    "Pokaż telefon. "
                    "Pokaż psa. "
                    "Pokaż kota. "
                    "Pokaż samochód. "
                    "Pokaż laptop. "
                    "Pokaż butelkę. "
                    "Pokaż wszystkie przedmioty. "
                    "Przestań szukać. "
                    "Zakończ. "
                    "Potwierdzam. "
                    "Nie."
                )
            )

            text = " ".join(
                segment.text for segment in segments
            ).strip()

            if not text:
                print("Nie rozpoznano wypowiedzi.")
                return

            print("Rozpoznano:", text)

            if len(text) < 3:
                print("Zignorowano zbyt krótką wypowiedź.")
                return

            # Przekazanie tekstu do main.py
            self.command_queue.put(text)

        except Exception as error:

            print("Błąd rozpoznawania:", error)

    def listen(self):

        print("Ładowanie faster-whisper...")

        try:

            model = WhisperModel(
                "small",
                device="cpu",
                compute_type="int8"
            )

        except Exception as error:

            print("Nie udało się załadować Whisper:", error)
            return

        print("Model rozpoznawania mowy gotowy.")

        speaking = False

        recorded_audio = []

        silence_duration = 0
        speech_duration = 0

        silence_limit = 0.8
        max_recording = 7.0

        pre_buffer = deque(maxlen=4)

        min_speech_duration = 0.5

        block_size = int(
            self.sample_rate * self.chunk_duration
        )

        try:

            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_size,
                callback=self.microphone_callback
            ):

                self.calibrate_microphone()

                print("Nasłuchiwanie mikrofonu aktywne.")

                while self.running:

                    # Nie nagrywamy własnej odpowiedzi
                    if self.speaking_event.is_set():

                        speaking = False
                        recorded_audio = []
                        pre_buffer.clear()

                        silence_duration = 0
                        speech_duration = 0

                        self.clear_audio_queue()

                        time.sleep(0.1)
                        continue

                    try:

                        audio = self.audio_queue.get(
                            timeout=0.2
                        )

                    except queue.Empty:
                        continue

                    volume = np.sqrt(
                        np.mean(audio ** 2)
                    )

                    self.threshold = max(
                        0.00004,
                        self.noise_level * 2.8
                    )

                    # Aktualizacja poziomu szumu
                    if not speaking and volume < self.threshold:

                        self.noise_level = (
                            self.noise_level * 0.98
                            + volume * 0.02
                        )

                    # Wykrycie początku głosu
                    if volume > self.threshold:

                        if not speaking:

                            print("\nWykryto głos.")

                            speaking = True

                            recorded_audio = list(pre_buffer)

                            silence_duration = 0
                            speech_duration = 0

                        recorded_audio.append(audio)

                        speech_duration += self.chunk_duration
                        silence_duration = 0

                    elif speaking:

                        recorded_audio.append(audio)

                        silence_duration += self.chunk_duration

                    else:

                        pre_buffer.append(audio)

                    # Koniec wypowiedzi
                    if speaking and (
                        silence_duration >= silence_limit
                        or speech_duration >= max_recording
                    ):

                        speaking = False

                        if speech_duration >= min_speech_duration:

                            self.transcribe_audio(
                                model,
                                recorded_audio
                            )

                        else:

                            print("Wypowiedź była zbyt krótka.")

                        recorded_audio = []

                        silence_duration = 0
                        speech_duration = 0

                        pre_buffer.clear()

                        self.clear_audio_queue()

                        if self.running:
                            print("Nasłuchuję kolejnego polecenia...")

        except Exception as error:

            print("Błąd mikrofonu:", error)

        print("Nasłuchiwanie zakończone.")
