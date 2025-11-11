<<<<<<< HEAD
import sounddevice as sd, soundfile as sf, numpy as np
sr=44100; dur=3
print("Recording 3 s from device 1…")
x=sd.rec(int(dur*sr), samplerate=sr, channels=1, dtype="float32", device=1)
sd.wait()
rms=float(np.sqrt(np.mean(x**2)))
print("RMS:", round(rms, 5))
sf.write("test_mic.wav", x, sr)
print("Saved test_mic.wav")
=======
import sounddevice as sd, soundfile as sf, numpy as np
sr=44100; dur=3
print("Recording 3 s from device 1…")
x=sd.rec(int(dur*sr), samplerate=sr, channels=1, dtype="float32", device=1)
sd.wait()
rms=float(np.sqrt(np.mean(x**2)))
print("RMS:", round(rms, 5))
sf.write("test_mic.wav", x, sr)
print("Saved test_mic.wav")
>>>>>>> f2c6f1bb899b484d38f58067c85a56cacc0434b6
