# Aria Dictation

**Offline push-to-talk dictation for Windows** — hold Right Ctrl, speak, release. Your words are auto grammar-corrected, copied to your clipboard, and typed wherever your cursor is.

No internet required after first launch. No API keys. No accounts. No Python needed.

---

## Features

- **Push-to-talk** — hold Right Ctrl to record, release to transcribe
- **Auto grammar correction** — every transcription is cleaned up before it hits your clipboard
- **Bilingual** — English and Spanish, with auto-detect
- **Text Message rewrite** — rewrites your dictation as a professional + kind text message (2 versions)
- **Email rewrite** — rewrites your dictation as a professional + kind email (2 versions)
- **100% offline** after first launch — AI runs locally on your PC, no data ever leaves your machine
- **Always-on-top window** — stays visible while you work in any other app

---

## Download & Install (no Python required)

1. Go to the [Releases](../../releases) page
2. Download `AriaDictation.zip`
3. Unzip anywhere on your PC
4. Double-click `AriaDictation.exe`
5. Click **Start Download** — downloads ~2.7 GB of AI models (one time only)
6. After the download, the app is fully offline forever

> **System requirements:** Windows 10/11 (64-bit) · 4 GB RAM minimum (8 GB recommended) · 3 GB free disk space · Microphone

---

## How to Use

| Action | What to do |
|---|---|
| Dictate | Hold **Right Ctrl**, speak, release |
| Copy last | Click **Copy last** button |
| Clear display | Click **Clear** button |
| Rewrite as text message | Click **Text Message** — get 2 versions (Pro + Kind) |
| Rewrite as email | Click **Email** — get 2 versions (Pro + Kind) |
| Change language | Use the Language dropdown (Auto-detect / English / Espanol) |
| Copy only, no typing | Uncheck "Type into focused field" |

---

## Build from Source

If you want to run from source instead of the pre-built exe:

```bash
# Requires Python 3.12
git clone https://github.com/ccorreacabienterprise/aria-dictation.git
cd aria-dictation

python -m venv .venv
.venv\Scripts\pip install faster-whisper sounddevice numpy pyperclip pynput huggingface_hub
.venv\Scripts\pip install llama-cpp-python --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

.venv\Scripts\python dictate.py
```

On first run the app will download the AI models (~2.7 GB) automatically.

---

## How It Works

- **Speech recognition:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) running the `small` multilingual model locally (CPU, int8)
- **Grammar correction + rewrites:** [Phi-3.5-mini-instruct](https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF) (Q4_K_M, ~2.2 GB) via [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) — runs fully on CPU, GPU-accelerated if available
- **UI:** Python tkinter (standard library)
- **Packaging:** PyInstaller `--onedir`

All AI processing happens on your machine. No data is sent anywhere.

---

## License

MIT — see [LICENSE](LICENSE)
