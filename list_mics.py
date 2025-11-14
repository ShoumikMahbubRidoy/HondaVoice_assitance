import sounddevice as sd

print("=== Available Audio Devices ===")
for idx, device in enumerate(sd.query_devices()):
    print(f"{idx}: {device['name']}  (in={device['max_input_channels']}, out={device['max_output_channels']})")
