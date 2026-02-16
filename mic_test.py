import sounddevice as sd
import soundfile as sf

fs = 44100
duration = 5  # seconds
print("Recording for", duration, "seconds...")
data = sd.rec(int(duration * fs), samplerate=fs, channels=1)
sd.wait()
sf.write("mic_test.wav", data, fs)
print("Saved mic_test.wav - play it to verify audio.")