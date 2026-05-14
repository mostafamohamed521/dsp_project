import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import soundfile as sf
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

def run():
    if not os.path.exists(AUDIO_PATH):
        signal, sr = create_sample_audio()
    else:
        signal, sr = librosa.load(AUDIO_PATH, sr=None, mono=True)
    
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    librosa.display.waveshow(signal, sr=sr)
    plt.title("Original Audio Signal")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    
    D = librosa.stft(signal)
    magnitude = np.abs(D)
    phase = np.angle(D)
    
    plt.subplot(2, 2, 2)
    S_db = librosa.amplitude_to_db(magnitude, ref=np.max)
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz')
    plt.title("Spectrogram (STFT)")
    plt.colorbar(format='%+2.0f dB')
    
    noise_est = np.mean(magnitude[:, :10], axis=1, keepdims=True)
    magnitude_clean = magnitude - 0.5 * noise_est
    magnitude_clean = np.maximum(magnitude_clean, 0)
    D_clean = magnitude_clean * np.exp(1j * phase)
    signal_clean = librosa.istft(D_clean)
    
    sf.write(os.path.join(OUTPUT_AUDIO_DIR, "denoised_audio.wav"), signal_clean, sr)
    
    plt.subplot(2, 2, 3)
    librosa.display.waveshow(signal_clean, sr=sr)
    plt.title("Denoised Signal (Spectral Subtraction)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    
    fft_orig = np.fft.fft(signal)
    fft_clean = np.fft.fft(signal_clean)
    freqs = np.fft.fftfreq(len(signal), 1/sr)[:len(signal)//2]
    plt.subplot(2, 2, 4)
    plt.plot(freqs, np.abs(fft_orig[:len(signal)//2]), label='Original', alpha=0.7)
    plt.plot(freqs, np.abs(fft_clean[:len(signal)//2]), label='Denoised', alpha=0.7)
    plt.title("Frequency Spectrum Comparison")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.legend()
    plt.xlim(0, sr//2)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_AUDIO_DIR, "audio_processing_results.png"))
    plt.show()