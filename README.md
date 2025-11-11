# Streaming Live Voice Assistant

> **Real-time bilingual (English + Japanese) voice assistant with intent classification and UDP integration for Unity and embedded systems**

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)]()

---

## Overview

This project implements a production-ready voice assistant system that provides real-time speech recognition, intent classification, and action routing. The system is designed for seamless integration with Unity applications, embedded systems, and IoT devices through UDP communication.

### Key Capabilities

- **Real-time Audio Processing**: Streaming transcription using OpenAI Whisper with minimal latency
- **Bilingual Support**: Native handling of English and Japanese with mixed-language capability
- **Intent Classification**: ML-powered intent recognition using trained SVM models
- **UDP Communication**: Reliable message broadcasting for external system integration
- **Speaker Identification**: Optional speaker recognition for personalized interactions
- **Modular Architecture**: Extensible design supporting custom routing and device control

---

## Table of Contents

- [Features](#features)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [UDP Protocol](#udp-protocol)
- [Intent System](#intent-system)
- [Extending the System](#extending-the-system)
- [Troubleshooting](#troubleshooting)
- [Performance Optimization](#performance-optimization)
- [Contributing](#contributing)
- [License](#license)

---

## Features

### Core Functionality

- **Streaming Speech Recognition**
  - Real-time audio capture via SoundDevice (WASAPI)
  - OpenAI Whisper ASR integration (tiny/base/small models)
  - Low-latency transcription pipeline
  - Voice Activity Detection (VAD)

- **Intent Classification Engine**
  - Pre-trained SVM classifier with calibration
  - TF-IDF vectorization for robust feature extraction
  - Text normalization for consistent processing
  - Fuzzy matching fallback for unknown phrases

- **Multi-Channel Communication**
  - UDP broadcasting for real-time action commands
  - Transcript streaming for logging and monitoring
  - Optional CAN bus integration for automotive systems

- **Speaker Recognition** (Optional)
  - Voice embedding-based identification
  - Speaker enrollment and verification
  - Multi-user session management

---

## System Architecture

```
┌─────────────────────────────┐
│   Microphone Input          │
│   (SoundDevice WASAPI)      │
└──────────────┬──────────────┘
               │ float32 PCM
               ▼
┌─────────────────────────────┐
│   Whisper ASR Engine        │
│   (tiny/base/small)         │
└──────────────┬──────────────┘
               │ Transcribed Text
               ▼
┌─────────────────────────────┐
│   Text Normalizer           │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│   Intent Classifier         │
│   (Normalizer + TF-IDF +    │
│    Calibrated SVM)          │
└──────────────┬──────────────┘
               │
        ┌──────┴──────┐
        ▼             ▼
┌──────────────┐  ┌──────────────┐
│   UDP Out    │  │ Local Router │
│ (Unity/RPi)  │  │ (Debug Hooks)│
└──────────────┘  └──────────────┘
```

---

## Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (optional, for faster inference)
- Microphone with proper drivers

### Step 1: Environment Setup

```bash
# Create a new conda environment
conda create -n voice python=3.10
conda activate voice

# Install core dependencies
pip install numpy sounddevice torch torchaudio openai-whisper rapidfuzz joblib scikit-learn

# Optional: For speaker identification
pip install onnxruntime
```

### Step 2: Clone Repository

```bash
git clone https://github.com/ShoumikMahbubRidoy/streaming-voice-assistant.git
cd streaming-voice-assistant
```

### Step 3: Verify Model Files

Ensure the following files are present in your project directory:

```
Voice_Recognition/
├── streaming_live_voice_assistant.py
├── text_normalizer.py
├── intent_model.joblib          # Required
├── intent_labels.json           # Required
├── fallback_phrases.json        # Required
└── enrollments/                 # Optional (Speaker ID)
    └── speaker_embeddings.pkl
```

### Step 4: Test Installation

```bash
python streaming_live_voice_assistant.py --model tiny --debug
```

---

## Configuration

### Audio Settings

Configure your microphone input in the script:

```python
# Automatic device selection
DEVICE_NAME_HINT = "Mic Array"  # Partial match for device name
SAMPLE_RATE = 48000             # Audio sample rate (Hz)
CHUNK_DURATION = 2.0            # Processing chunk size (seconds)
```

### UDP Configuration

Modify network settings for your target system:

```python
UDP_IP = "192.168.0.10"    # Target IP address
UDP_PORT = 9000            # Target port
```

### Model Selection

Choose Whisper model based on your requirements:

| Model  | Speed | Accuracy | VRAM Usage | Use Case |
|--------|-------|----------|------------|----------|
| `tiny` | Fast  | Good     | ~1 GB      | Real-time, embedded |
| `base` | Medium| Better   | ~1.5 GB    | Balanced performance |
| `small`| Slow  | Best     | ~2.5 GB    | High accuracy needs |

---

## Usage

### Basic Usage

```bash
# Start with default settings (base model)
python streaming_live_voice_assistant.py

# Use tiny model for faster processing
python streaming_live_voice_assistant.py --model tiny

# Enable debug mode for detailed logging
python streaming_live_voice_assistant.py --model base --debug

# Specify microphone device
python streaming_live_voice_assistant.py --device 2
```

### Command-Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | Whisper model size (tiny/base/small) | `base` |
| `--device` | Microphone device index | Auto-detect |
| `--debug` | Enable verbose logging | `False` |
| `--language` | Force language (en/ja/auto) | `auto` |

### Example Session

```
[i] Using input device 2: Mic Array @ 48000 Hz
[i] Torch / ASR device: cuda
[READY] Speak freely in English, Japanese, or mixed (Ctrl+C to stop)

[USER SAID] メニューオン
[UDP→192.168.0.10:9000] result/メニューオン
[UDP→192.168.0.10:9000] action/menu_on
[ROUTER] intent=MENU_ON conf=0.93
[ACTION] MENU_ON

[USER SAID] set ambient to red
[UDP→192.168.0.10:9000] result/set ambient to red
[UDP→192.168.0.10:9000] action/red
[ROUTER] intent=AMBIENT_SET_COLOR conf=0.87
[ACTION] AMBIENT_SET_COLOR (color=red)
```

---

## UDP Protocol

### Message Format

The system sends two types of UDP messages:

#### 1. Transcript Messages
```
result/<spoken_text>
```
Sent for every recognized phrase, regardless of intent.

**Example:**
```
result/menu on
result/こんにちは
result/set ambient to blue
```

#### 2. Action Commands
```
action/<keyword>
```
Sent only for recognized intents with confidence above threshold.

**Example:**
```
action/menu_on
action/car_demo
action/blue
```

### Supported Actions

| Intent | UDP Command | Example Trigger Phrases |
|--------|-------------|-------------------------|
| `MENU_ON` | `action/menu_on` | "menu on", "メニューオン" |
| `MENU_OFF` | `action/menu_off` | "menu off", "メニューを閉じて" |
| `CAR_DEMO` | `action/car_demo` | "car demo", "カーデモ開始" |
| `GESTURE` | `action/gesture` | "gesture mode", "ジェスチャーモード" |
| `VOICE` | `action/voice` | "voice recognition", "音声認識" |
| `BACKEND` | `action/backend` | "open backend", "バックエンド" |
| `AMBIENT_SET_COLOR` | `action/<color>` | "ambient light red", "青にして" |

### Unity Integration Example (C#)

```csharp
using System.Net;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

public class VoiceCommandReceiver : MonoBehaviour
{
    private UdpClient udpClient;
    private IPEndPoint remoteEndPoint;
    
    void Start()
    {
        udpClient = new UdpClient(9000);
        remoteEndPoint = new IPEndPoint(IPAddress.Any, 9000);
        udpClient.BeginReceive(ReceiveCallback, null);
    }
    
    void ReceiveCallback(IAsyncResult ar)
    {
        byte[] receivedBytes = udpClient.EndReceive(ar, ref remoteEndPoint);
        string message = Encoding.UTF8.GetString(receivedBytes);
        
        ProcessCommand(message);
        
        udpClient.BeginReceive(ReceiveCallback, null);
    }
    
    void ProcessCommand(string message)
    {
        if (message.StartsWith("action/"))
        {
            string action = message.Substring(7);
            ExecuteAction(action);
        }
        else if (message.StartsWith("result/"))
        {
            string transcript = message.Substring(7);
            Debug.Log($"Voice transcript: {transcript}");
        }
    }
    
    void ExecuteAction(string action)
    {
        switch (action)
        {
            case "menu_on":
                ShowMenu();
                break;
            case "menu_off":
                HideMenu();
                break;
            case "car_demo":
                StartCarDemo();
                break;
            // Add more actions as needed
        }
    }
}
```

---

## Intent System

### Classification Pipeline

1. **Text Normalization**: Removes noise, normalizes whitespace
2. **Feature Extraction**: TF-IDF vectorization
3. **Classification**: Calibrated SVM with confidence scores
4. **Fallback Matching**: RapidFuzz for unknown phrases

### Adding New Intents

#### Step 1: Update Training Dataset

Add new examples to your training CSV:

```csv
phrase,intent,slots,lang
"open navigation,NAVIGATION,{},en"
"ナビを開いて,NAVIGATION,{},ja"
```

#### Step 2: Retrain Model

```bash
python train_intent_classifier.py --input data/training.csv --output intent_model.joblib
```

#### Step 3: Update Action Mapping

Edit `streaming_live_voice_assistant.py`:

```python
INTENT_TO_ACTION = {
    "MENU_ON": "action/menu_on",
    "MENU_OFF": "action/menu_off",
    "NAVIGATION": "action/navigation",  # New intent
    # ... other mappings
}
```

### Custom Color Support

To add new ambient colors, modify the `_color_from_text()` function:

```python
def _color_from_text(text):
    """Extract color from text."""
    text_lower = text.lower()
    color_map = {
        "red": ["red", "赤", "あか"],
        "blue": ["blue", "青", "あお"],
        "green": ["green", "緑", "みどり"],
        "purple": ["purple", "紫", "むらさき"],  # New color
    }
    
    for color, keywords in color_map.items():
        if any(kw in text_lower for kw in keywords):
            return color
    return None
```

---

## Extending the System

### Adding CAN Bus Support

For automotive integration:

```python
import can

class CANRouter:
    def __init__(self, channel='can0', bustype='socketcan'):
        self.bus = can.interface.Bus(channel=channel, bustype=bustype)
    
    def send_action(self, action):
        """Send action command over CAN bus."""
        msg = can.Message(
            arbitration_id=0x123,
            data=action.encode('utf-8'),
            is_extended_id=False
        )
        self.bus.send(msg)

# Integration in main script
can_router = CANRouter()

def route_action(intent, confidence):
    action = INTENT_TO_ACTION.get(intent)
    if action and confidence > 0.7:
        can_router.send_action(action)
```

### Custom Wake Word Detection

```python
import pvporcupine

porcupine = pvporcupine.create(
    access_key='YOUR_ACCESS_KEY',
    keywords=['computer', 'hey-siri']
)

def process_audio_with_wake_word(audio_chunk):
    keyword_index = porcupine.process(audio_chunk)
    if keyword_index >= 0:
        # Wake word detected, start listening
        return True
    return False
```

### Speaker Verification

```python
def verify_speaker(audio, target_speaker_id):
    """Verify if audio matches enrolled speaker."""
    embedding = extract_speaker_embedding(audio)
    similarity = cosine_similarity(
        embedding,
        enrolled_embeddings[target_speaker_id]
    )
    return similarity > 0.75  # Threshold
```

---

## Troubleshooting

### Common Issues

#### No Microphone Found

**Problem:** `OSError: No input device found`

**Solution:**
```python
import sounddevice as sd
print(sd.query_devices())  # List all devices

# Update device selection
DEVICE_NAME_HINT = "Your Microphone Name"
```

#### Whisper Performance Issues

**Problem:** Slow transcription, high latency

**Solutions:**
- Use `--model tiny` for faster processing
- Enable CUDA: Ensure PyTorch is installed with CUDA support
- Reduce chunk duration: `CHUNK_DURATION = 1.5`
- Use FP16 inference (requires GPU)

#### UDP Messages Not Received

**Problem:** Unity or target system not receiving messages

**Checklist:**
- Verify firewall settings allow UDP on port 9000
- Confirm target IP address is correct
- Test with UDP listener tool (e.g., `netcat`)
- Check network connectivity

```bash
# Test UDP with netcat
nc -u -l 9000  # Listen on port 9000
```

#### Intent Classification Issues

**Problem:** Incorrect or no intent detected

**Solutions:**
1. Check `fallback_phrases.json` for similar phrases
2. Increase training data for underrepresented intents
3. Review normalization rules in `text_normalizer.py`
4. Lower confidence threshold temporarily for debugging

#### Normalizer Loading Error

**Problem:** `AttributeError: 'Normalizer' object has no attribute 'X'`

**Solution:**
The system auto-rebuilds a default normalizer. Verify your training pipeline exports all normalizer attributes.

---

## Performance Optimization

### Hardware Recommendations

**Minimum Specifications:**
- CPU: 4 cores @ 2.5 GHz
- RAM: 8 GB
- GPU: Not required (CPU inference supported)

**Recommended Specifications:**
- CPU: 8 cores @ 3.0 GHz
- RAM: 16 GB
- GPU: NVIDIA GPU with 4+ GB VRAM (for `small` model)

### Latency Optimization

| Configuration | Expected Latency | Quality |
|---------------|------------------|---------|
| Tiny + CPU | 0.5-1.0s | Good |
| Base + CPU | 1.0-2.0s | Better |
| Base + GPU | 0.3-0.6s | Better |
| Small + GPU | 0.5-1.0s | Best |

### Memory Optimization

```python
# Enable gradient checkpointing (if memory constrained)
import torch
torch.cuda.empty_cache()

# Use FP16 precision
model = whisper.load_model("base", device="cuda").half()
```

---

## Project Structure

```
Voice_Recognition/
│
├── streaming_live_voice_assistant.py   # Main application
├── text_normalizer.py                  # Text preprocessing
├── train_intent_classifier.py          # Model training script
│
├── models/
│   ├── intent_model.joblib            # Trained classifier
│   ├── intent_labels.json             # Label mappings
│   └── fallback_phrases.json          # Fuzzy match database
│
├── data/
│   └── training.csv                   # Training dataset
│
├── enrollments/                        # Speaker ID data
│   └── speaker_embeddings.pkl
│
├── logs/                              # Application logs
│   └── voice_assistant.log
│
├── tests/                             # Unit tests
│   ├── test_classifier.py
│   └── test_udp.py
│
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
└── LICENSE                            # MIT License
```

---

## Contributing

We welcome contributions! Please follow these guidelines:

### Development Setup

```bash
# Fork and clone the repository
git clone https://github.com/YOUR_USERNAME/streaming-voice-assistant.git
cd streaming-voice-assistant

# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/
```

### Contribution Process

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes with clear commit messages
3. Add tests for new functionality
4. Ensure all tests pass: `pytest`
5. Submit a pull request with detailed description

### Code Style

- Follow PEP 8 guidelines
- Use type hints for function signatures
- Document functions with docstrings
- Maintain backward compatibility

---

## Roadmap

### Planned Features

- [ ] Web-based configuration interface
- [ ] Multi-speaker conversation tracking
- [ ] Context-aware intent prediction
- [ ] MQTT protocol support
- [ ] Docker containerization
- [ ] REST API for remote control
- [ ] Cloud deployment guide (AWS/Azure)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2025 Shoumik Mahbub Ridoy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Acknowledgments

- **OpenAI Whisper** - State-of-the-art speech recognition
- **Scikit-learn** - Machine learning framework
- **SoundDevice** - Cross-platform audio I/O
- **RapidFuzz** - Fast fuzzy string matching

---

## Citation

If you use this project in your research or product, please cite:

```bibtex
@software{mahbub2025voice,
  author = {Mahbub Ridoy, Shoumik},
  title = {Streaming Live Voice Assistant: Bilingual Real-time Speech Recognition},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/ShoumikMahbubRidoy/streaming-voice-assistant}
}
```

---

## Contact & Support

**Author:** Shoumik Mahbub Ridoy  
**Organization:** Sivax R&D Japan  
**Role:** AI and Embedded Systems R&D Engineer  
**GitHub:** [@ShoumikMahbubRidoy](https://github.com/ShoumikMahbubRidoy)  
**Email:** [shoumik.ridoy@sivax.jp](mailto:	smr14421ridoy@gmail.com)

### Support Resources

- **Documentation:** [Full documentation](https://github.com/ShoumikMahbubRidoy/streaming-voice-assistant/wiki)
- **Issue Tracker:** [Report bugs](https://github.com/ShoumikMahbubRidoy/streaming-voice-assistant/issues)
- **Discussions:** [Community forum](https://github.com/ShoumikMahbubRidoy/streaming-voice-assistant/discussions)

---

## Project Status

![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)
![Coverage](https://img.shields.io/badge/coverage-85%25-green.svg)
![Last Commit](https://img.shields.io/github/last-commit/ShoumikMahbubRidoy/streaming-voice-assistant.svg)

**Current Version:** 1.0.0  
**Status:** Production Ready  
**Last Updated:** November 2025

---

<div align="center">
  <strong>Built with ❤️ for seamless human-computer interaction</strong>
  <br>
  <sub>Empowering next-generation voice interfaces</sub>
</div>