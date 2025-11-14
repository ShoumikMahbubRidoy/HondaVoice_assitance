import sounddevice as sd

device = 15
print("Testing supported sample rates for device:", device)

rates = [8000, 16000, 22050, 32000, 44100, 48000]
for r in rates:
    try:
        sd.check_input_settings(device=device, samplerate=r)
        print(f"✔ OK: {r} Hz")
    except Exception as e:
        print(f"✘ FAIL: {r} Hz  — {e}")
