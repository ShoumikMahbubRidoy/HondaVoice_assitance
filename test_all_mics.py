<<<<<<< HEAD
import sounddevice as sd, soundfile as sf, numpy as np

sr = 44100   # recording sample rate
dur = 3      # record 3 seconds for each device

for i in range(0, 17):  # test device IDs 0–16
    print(f"\n🎙️ Testing device {i} ... Speak clearly for 3 seconds!")
    try:
        # record 3 seconds of audio from this device
        x = sd.rec(int(dur * sr), samplerate=sr, channels=1, dtype="float32", device=i)
        sd.wait()

        # measure how strong the signal is
        rms = float(np.sqrt(np.mean(x**2)))
        print(f"Device {i} RMS={rms:.4f}")

        # save the file so you can listen
        filename = f"test_dev{i}.wav"
        sf.write(filename, x, sr)
        print(f"Saved {filename}")
    except Exception as e:
        print(f"❌ Device {i} error: {e}")
=======
import sounddevice as sd, soundfile as sf, numpy as np

sr = 44100   # recording sample rate
dur = 3      # record 3 seconds for each device

for i in range(0, 17):  # test device IDs 0–16
    print(f"\n🎙️ Testing device {i} ... Speak clearly for 3 seconds!")
    try:
        # record 3 seconds of audio from this device
        x = sd.rec(int(dur * sr), samplerate=sr, channels=1, dtype="float32", device=i)
        sd.wait()

        # measure how strong the signal is
        rms = float(np.sqrt(np.mean(x**2)))
        print(f"Device {i} RMS={rms:.4f}")

        # save the file so you can listen
        filename = f"test_dev{i}.wav"
        sf.write(filename, x, sr)
        print(f"Saved {filename}")
    except Exception as e:
        print(f"❌ Device {i} error: {e}")
>>>>>>> f2c6f1bb899b484d38f58067c85a56cacc0434b6
