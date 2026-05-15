import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import soundfile as sf
import sounddevice as sd
import wave
from playsound import playsound
import winsound
import speech_recognition as sr
import os
from config import AUDIO_PATH, OUTPUT_AUDIO_DIR

def create_sample_audio():
    sr = 16000
    t = np.linspace(0, 3, int(sr * 3))
    freq = 440
    signal = 0.5 * np.sin(2 * np.pi * freq * t)
    noise = 0.1 * np.random.randn(len(signal))
    signal_noisy = signal + noise
    sf.write(AUDIO_PATH, signal_noisy, sr)
    return signal_noisy, sr

def read_wave_properties():
    print("\n--- Reading WAV Properties (wave module) ---")
    obj = wave.open(AUDIO_PATH, "rb")
    print("number of channels", obj.getnchannels())
    print("sample width", obj.getsampwidth())
    print("frame rate", obj.getframerate())
    print("number of frames", obj.getnframes())
    print("parameters", obj.getparams())
    t_audio = obj.getnframes() / obj.getframerate()
    print("duration (seconds):", t_audio)
    frames = obj.readframes(-1)
    print("frames type:", type(frames), "len:", len(frames))
    obj.close()
    return t_audio

def record_audio_sounddevice(duration=5, samplerate=44100):
    print("\n--- Recording Audio (sounddevice) ---")
    print("Recording...")
    audio = sd.rec(int(samplerate * duration), samplerate=samplerate, channels=1)
    sd.wait()
    print("Finished recording")
    save_path = os.path.join(OUTPUT_AUDIO_DIR, "recorded_voice.wav")
    sf.write(save_path, audio, samplerate)
    print(f"Saved recorded audio to {save_path}")
    return audio, samplerate

def read_with_soundfile():
    print("\n--- Reading with soundfile ---")
    data, fs = sf.read(AUDIO_PATH, dtype='float32')
    print("Data shape:", data.shape, "Sample rate:", fs)
    return data, fs

def read_with_librosa():
    print("\n--- Reading with librosa ---")
    signal, sr = librosa.load(AUDIO_PATH, sr=None, mono=True)
    print("Sample rate:", sr)
    print("Number of samples:", len(signal))
    print("Duration:", len(signal)/sr, "seconds")
    return signal, sr

def speech_recognition_from_file(offset=4, duration=3):
    print("\n--- Speech Recognition from File ---")
    recognizer = sr.Recognizer()
    harvard = sr.AudioFile(AUDIO_PATH)
    with harvard as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.2)
        audio = recognizer.record(source, offset=offset, duration=duration)
        print("Audio recorded from file:", audio)
    try:
        text = recognizer.recognize_google(audio, show_all=False)
        print(f"You said: {text}")
    except sr.UnknownValueError:
        print("Sorry, I couldn't understand that.")
    except sr.RequestError:
        print("Sorry, there was an error processing your request.")
    return audio

def remove_noise_spectral_subtraction(signal, sr):
    print("\n--- Spectral Subtraction Noise Reduction ---")
    D = librosa.stft(signal)
    magnitude = np.abs(D)
    phase = np.angle(D)
    noise_level = np.mean(magnitude[:1000])
    cleaned_magnitude = np.maximum(magnitude - noise_level, 0)
    cleaned_D = cleaned_magnitude * np.exp(1j * phase)
    cleaned_signal = librosa.istft(cleaned_D)
    return cleaned_signal, D, magnitude, cleaned_magnitude

def plot_audio_results(original, cleaned, sr, D, magnitude, cleaned_magnitude):
    plt.figure(figsize=(15, 10))

    plt.subplot(3, 2, 1)
    librosa.display.waveshow(original, sr=sr)
    plt.title("Original Audio Signal")
    plt.xlabel("Time (s)"); plt.ylabel("Amplitude")

    plt.subplot(3, 2, 2)
    S_db = librosa.amplitude_to_db(magnitude, ref=np.max)
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz')
    plt.title("Spectrogram (Original STFT)")
    plt.colorbar(format='%+2.0f dB')

    plt.subplot(3, 2, 3)
    librosa.display.waveshow(cleaned, sr=sr)
    plt.title("Denoised Signal (Spectral Subtraction)")
    plt.xlabel("Time (s)"); plt.ylabel("Amplitude")

    plt.subplot(3, 2, 4)
    cleaned_db = librosa.amplitude_to_db(cleaned_magnitude, ref=np.max)
    librosa.display.specshow(cleaned_db, sr=sr, x_axis='time', y_axis='hz')
    plt.title("Denoised Spectrogram")
    plt.colorbar(format='%+2.0f dB')

    fft_orig = np.fft.fft(original)
    fft_clean = np.fft.fft(cleaned)
    freqs = np.fft.fftfreq(len(original), 1/sr)[:len(original)//2]
    plt.subplot(3, 2, 5)
    plt.plot(freqs, np.abs(fft_orig[:len(original)//2]), label='Original', alpha=0.7)
    plt.plot(freqs, np.abs(fft_clean[:len(original)//2]), label='Denoised', alpha=0.7)
    plt.title("Frequency Spectrum Comparison")
    plt.xlabel("Frequency (Hz)"); plt.ylabel("Magnitude")
    plt.legend(); plt.xlim(0, sr//2)

    plt.subplot(3, 2, 6)
    plt.plot(original[:sr], label='Original', alpha=0.5)
    plt.plot(cleaned[:sr], label='Denoised', alpha=0.5)
    plt.title("First Second Comparison")
    plt.xlabel("Sample"); plt.ylabel("Amplitude")
    plt.legend()

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_AUDIO_DIR, "audio_processing_results.png")
    plt.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()

def run():
    os.makedirs(OUTPUT_AUDIO_DIR, exist_ok=True)

    if not os.path.exists(AUDIO_PATH):
        print("Creating sample audio file...")
        create_sample_audio()

    read_wave_properties()
    read_with_soundfile()
    signal, sr = read_with_librosa()


    try:
        speech_recognition_from_file(offset=2, duration=5)
    except Exception as e:
        print("Speech recognition failed:", e)

    cleaned_signal, D, magnitude, cleaned_magnitude = remove_noise_spectral_subtraction(signal, sr)

    clean_path = os.path.join(OUTPUT_AUDIO_DIR, "cleaned_audio.wav")
    sf.write(clean_path, cleaned_signal, sr)
    print(f"Saved cleaned audio to {clean_path}")

    obj_new = wave.open(os.path.join(OUTPUT_AUDIO_DIR, "sound_copy.wav"), "wb")
    obj_new.setnchannels(1)
    obj_new.setsampwidth(2)
    obj_new.setframerate(sr)
    audio_int16 = (signal * 32767).astype(np.int16)
    obj_new.writeframes(audio_int16.tobytes())
    obj_new.close()
    print("Saved copy using wave module.")

    plot_audio_results(signal, cleaned_signal, sr, D, magnitude, cleaned_magnitude)

