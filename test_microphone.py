
import sounddevice as sd
import numpy as np
import time

print("TEST MIKROFONU")
print("Mów przez około 10 sekund.\n")

duration = 10
sample_rate = 16000
block_size = 4000

def callback(indata, frames, time_info, status):

    audio = indata[:, 0]

    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))

    print(
        f"RMS: {rms:.6f} | MAX: {peak:.6f}"
    )

with sd.InputStream(
    samplerate=sample_rate,
    channels=1,
    dtype="float32",
    blocksize=block_size,
    callback=callback
):

    time.sleep(duration)

print("\nKoniec testu.")
