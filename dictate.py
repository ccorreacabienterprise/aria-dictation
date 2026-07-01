"""
Aria Dictation — Standalone Distributable
==========================================
Hold RIGHT CTRL -> speak -> release -> text is auto grammar-corrected,
copied to clipboard, and typed where your cursor is.

Buttons: Text Message and Email rewrite via local AI (no internet after setup).
Language: Auto-detect, English, Espanol.
100% offline after first-run model download (~2.7 GB, one time only).
"""

import sys
import os
import json
import queue
import threading
import re
from pathlib import Path

import numpy as np
import sounddevice as sd
import pyperclip
from pynput import keyboard
import tkinter as tk
from tkinter import ttk

# ── App data paths ───────────────────────────────────────────────────────────
APP_DATA    = Path(os.environ.get("APPDATA", Path.home())) / "AriaDictation"
MODELS_DIR  = APP_DATA / "models"
CONFIG_FILE = APP_DATA / "config.json"
APP_DATA.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── Model specs ──────────────────────────────────────────────────────────────
WHISPER_MODEL_SIZE = "small"
WHISPER_CACHE      = MODELS_DIR / "whisper"
LLM_REPO           = "bartowski/Phi-3.5-mini-instruct-GGUF"
LLM_FILENAME       = "Phi-3.5-mini-instruct-Q4_K_M.gguf"
LLM_PATH           = MODELS_DIR / LLM_FILENAME

# ── Audio config ─────────────────────────────────────────────────────────────
HOTKEY      = keyboard.Key.ctrl_r
MIC_HINT    = "K66"
TRAIL_SPACE = True
MIN_SECONDS = 0.3
SILENCE_RMS = 0.004
WHISPER_SR  = 16000

# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "language": "auto",
    "type_into_field": True,
    "setup_complete": False
}

def load_config():
    if CONFIG_FILE.exists():
        try:
            return {**DEFAULT_CONFIG, **json.loads(CONFIG_FILE.read_text(encoding="utf-8"))}
        except Exception:
            pass
    return dict(DEFAULT_CONFIG)

def save_config(cfg):
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

# ── Beep ──────────────────────────────────────────────────────────────────────
try:
    import winsound
    def beep(on):
        try: winsound.Beep(880 if on else 520, 110)
        except Exception: pass
except Exception:
    def beep(on): pass

# ── Events queue (worker threads -> GUI thread) ───────────────────────────────
events = queue.Queue()

# ── LLM Engine ───────────────────────────────────────────────────────────────
class LLMEngine:
    def __init__(self):
        self._llm  = None
        self._lock = threading.Lock()

    def warmup(self):
        """Pre-load the model in a background thread at startup."""
        try:
            events.put(("status", "Loading AI model (first time may take 20s)..."))
            self._get_llm()
            events.put(("llm_ready", None))
        except Exception as e:
            events.put(("status", f"AI load error: {e}"))

    def _get_llm(self):
        if self._llm is None:
            with self._lock:
                if self._llm is None:
                    from llama_cpp import Llama
                    self._llm = Llama(
                        model_path=str(LLM_PATH),
                        n_ctx=2048,
                        n_threads=min(os.cpu_count() or 4, 6),
                        n_gpu_layers=-1,   # use GPU if available, CPU if not
                        verbose=False
                    )
        return self._llm

    def correct_grammar(self, text, lang_code):
        """Fix grammar/spelling silently after every transcription."""
        lang_name = "Spanish" if lang_code == "es" else "English"
        llm = self._get_llm()
        prompt = (
            f"<|user|>Correct the grammar, spelling, and punctuation of this {lang_name} text. "
            f"Return ONLY the corrected text — no explanation, no quotes, nothing else:\n\n"
            f"{text}<|end|>\n<|assistant|>"
        )
        result = llm(prompt, max_tokens=400, temperature=0.1, stop=["<|end|>", "<|user|>"])
        corrected = result["choices"][0]["text"].strip()
        return corrected if corrected else text

    def prokin_rewrite(self, text, mode, lang_code):
        """Rewrite as Text Message or Email — V1 Professional + V2 Kind."""
        lang_name = "Spanish" if lang_code == "es" else "English"
        fmt = (
            "short text message (2-4 sentences, casual but clear)"
            if mode == "text_message"
            else "email (greeting, body, sign-off — NO Subject line)"
        )
        llm = self._get_llm()
        prompt = (
            f"<|user|>Rewrite this {lang_name} message as a {fmt} in TWO versions.\n\n"
            f"V1 — Professional: tight, direct, confident, no filler words.\n"
            f"V2 — Kind: warm, same facts and requests, human tone.\n\n"
            f"Rules: keep ALL original facts, dates, and requests. Rewrite tone only. "
            f"Do NOT include a Subject line. Body text only. Reply in {lang_name}.\n\n"
            f"Original:\n{text}\n\n"
            f"Use EXACTLY this format:\nV1:\n[text]\n\nV2:\n[text]<|end|>\n<|assistant|>"
        )
        result = llm(prompt, max_tokens=800, temperature=0.3, stop=["<|end|>", "<|user|>"])
        raw = result["choices"][0]["text"].strip()

        m = re.search(r"V1:\s*(.*?)\s*V2:\s*(.*)", raw, re.DOTALL)
        if m:
            return m.group(1).strip(), m.group(2).strip()
        # fallback: split in half
        lines = raw.split("\n")
        mid = max(len(lines) // 2, 1)
        return "\n".join(lines[:mid]).strip(), "\n".join(lines[mid:]).strip()


# ── Whisper + push-to-talk engine ────────────────────────────────────────────
class Engine:
    def __init__(self, llm_engine, cfg):
        self.llm = llm_engine
        self.cfg = cfg
        self.kbd = keyboard.Controller()

        events.put(("status", "Loading speech model..."))
        from faster_whisper import WhisperModel
        self.model = WhisperModel(
            WHISPER_MODEL_SIZE, device="cpu", compute_type="int8",
            download_root=str(WHISPER_CACHE)
        )

        self.dev_index, self.dev_name, self.dev_sr = self._pick_device()
        self.recording = False
        self.frames    = []

        self.stream = sd.InputStream(
            samplerate=self.dev_sr, channels=1, dtype="float32",
            callback=self._on_audio, device=self.dev_index
        )
        self.stream.start()

        self.listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self.listener.start()

    def _pick_device(self):
        try:
            for idx, d in enumerate(sd.query_devices()):
                if d.get("max_input_channels", 0) > 0 and MIC_HINT.lower() in d["name"].lower():
                    return idx, d["name"], int(d.get("default_samplerate") or 48000)
        except Exception:
            pass
        try:
            di = sd.default.device[0]
            d  = sd.query_devices(di)
            return di, d["name"], int(d.get("default_samplerate") or 48000)
        except Exception:
            return None, "default", 48000

    def _on_audio(self, indata, frames, t, status):
        if self.recording:
            self.frames.append(indata.copy())

    def _on_press(self, key):
        if key == HOTKEY:
            self._start()

    def _on_release(self, key):
        if key == HOTKEY:
            threading.Thread(target=self._stop_and_transcribe, daemon=True).start()

    def _start(self):
        if self.recording:
            return
        self.frames    = []
        self.recording = True
        beep(True)
        events.put(("status", "Recording..."))

    def _stop_and_transcribe(self):
        if not self.recording:
            return
        self.recording = False
        beep(False)
        frames, self.frames = self.frames, []

        if not frames:
            events.put(("status", "Ready — hold Right Ctrl"))
            return

        audio = np.concatenate(frames).flatten().astype(np.float32)
        if (len(audio) < self.dev_sr * MIN_SECONDS or
                float(np.sqrt(np.mean(audio ** 2))) < SILENCE_RMS):
            events.put(("status", "Ready — hold Right Ctrl"))
            return

        events.put(("status", "Transcribing..."))

        # Resample to 16k if needed
        if self.dev_sr != WHISPER_SR:
            n  = int(round(len(audio) * WHISPER_SR / self.dev_sr))
            xo = np.linspace(0, 1, len(audio))
            xn = np.linspace(0, 1, n)
            audio = np.interp(xn, xo, audio).astype(np.float32)

        lang = None if self.cfg["language"] == "auto" else self.cfg["language"]
        segs, info = self.model.transcribe(audio, language=lang, beam_size=1, vad_filter=False)
        text = "".join(s.text for s in segs).strip()

        if not text:
            events.put(("status", "Ready — hold Right Ctrl"))
            return

        detected = getattr(info, "language", None) or "en"

        # Auto grammar correction
        events.put(("status", "Correcting grammar..."))
        try:
            text = self.llm.correct_grammar(text, detected)
        except Exception:
            pass

        # Copy to clipboard always
        try:
            pyperclip.copy(text)
        except Exception:
            pass

        # Type into focused field if toggle is on
        if self.cfg["type_into_field"]:
            self.kbd.type(text + (" " if TRAIL_SPACE else ""))

        events.put(("text", text))
        events.put(("status", f"Done [{detected}] — hold Right Ctrl"))

    def close(self):
        try: self.listener.stop()
        except Exception: pass
        try: self.stream.stop(); self.stream.close()
        except Exception: pass


# ── Pro-Kin result popup ──────────────────────────────────────────────────────
def open_prokin_window(root, label, v1, v2):
    win = tk.Toplevel(root)
    win.title(f"Pro-Kin: {label}")
    win.attributes("-topmost", True)
    win.geometry("500x480")
    win.minsize(400, 380)

    def make_section(title, text):
        tk.Label(win, text=title, font=("Segoe UI", 9, "bold"),
                 anchor="w").pack(fill="x", padx=10, pady=(10, 2))
        box = tk.Text(win, height=7, wrap="word", font=("Segoe UI", 10))
        box.insert("1.0", text)
        box.config(state="disabled")
        box.pack(fill="both", expand=True, padx=10)
        def _copy():
            try: pyperclip.copy(text)
            except Exception: pass
        tk.Button(win, text=f"Copy {title}", command=_copy,
                  font=("Segoe UI", 9)).pack(anchor="e", padx=10, pady=(2, 0))

    make_section("V1 — Professional", v1)
    make_section("V2 — Kind", v2)
    tk.Button(win, text="Close", command=win.destroy,
              font=("Segoe UI", 9)).pack(pady=10)


# ── Main App ──────────────────────────────────────────────────────────────────
class App:
    def __init__(self, root, cfg):
        self.root      = root
        self.cfg       = cfg
        self.last_text = ""
        self.engine    = None
        self.llm_engine = LLMEngine()

        root.title("Aria Dictation")
        root.attributes("-topmost", True)
        root.geometry("340x330")
        root.minsize(300, 290)

        # Status bar
        self.status = tk.Label(root, text="Starting...", anchor="w",
                               fg="#0a7", font=("Segoe UI", 10, "bold"))
        self.status.pack(fill="x", padx=10, pady=(10, 4))

        # Transcription display
        tk.Label(root, text="Last transcription:", anchor="w",
                 font=("Segoe UI", 8)).pack(fill="x", padx=10)
        self.box = tk.Text(root, height=5, wrap="word", font=("Segoe UI", 10))
        self.box.pack(fill="both", expand=True, padx=10, pady=4)
        self.box.config(state="disabled")

        # Type-into-field toggle
        self.type_var = tk.BooleanVar(value=cfg["type_into_field"])
        tk.Checkbutton(root, text="Type into focused field (off = copy only)",
                       variable=self.type_var, command=self._toggle_type,
                       font=("Segoe UI", 8)).pack(anchor="w", padx=8)

        # Language selector
        langrow = tk.Frame(root)
        langrow.pack(fill="x", padx=8, pady=(2, 0))
        tk.Label(langrow, text="Language:", font=("Segoe UI", 8)).pack(side="left")
        self._lang_map = {"Auto-detect": "auto", "English": "en", "Espanol": "es"}
        default_label  = next(
            (k for k, v in self._lang_map.items() if v == cfg["language"]), "Auto-detect"
        )
        self.lang_var = tk.StringVar(value=default_label)
        tk.OptionMenu(langrow, self.lang_var, *self._lang_map.keys(),
                      command=self._set_lang).pack(side="left")

        # Button row 1 — Copy last + Clear
        row1 = tk.Frame(root)
        row1.pack(fill="x", padx=10, pady=(6, 0))
        tk.Button(row1, text="Copy last", command=self.copy_last,
                  font=("Segoe UI", 10, "bold")).pack(
                      side="left", expand=True, fill="x", padx=(0, 4))
        tk.Button(row1, text="Clear", command=self.clear,
                  font=("Segoe UI", 10)).pack(side="left", padx=(4, 0))

        # Button row 2 — Text Message + Email
        row2 = tk.Frame(root)
        row2.pack(fill="x", padx=10, pady=(4, 10))
        tk.Button(row2, text="Text Message",
                  command=lambda: self._prokin("text_message"),
                  font=("Segoe UI", 10), bg="#1a6bb5", fg="white").pack(
                      side="left", expand=True, fill="x", padx=(0, 4))
        tk.Button(row2, text="Email",
                  command=lambda: self._prokin("email"),
                  font=("Segoe UI", 10), bg="#2e7d52", fg="white").pack(
                      side="left", expand=True, fill="x", padx=(4, 0))

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(100, self.poll)

        # Boot both engines in background
        threading.Thread(target=self._boot, daemon=True).start()

    def _boot(self):
        # Warm up LLM (runs in parallel with speech engine load)
        threading.Thread(target=self.llm_engine.warmup, daemon=True).start()
        # Load speech engine
        self.engine = Engine(self.llm_engine, self.cfg)

    def _toggle_type(self):
        self.cfg["type_into_field"] = bool(self.type_var.get())
        save_config(self.cfg)
        if self.engine:
            self.engine.cfg = self.cfg

    def _set_lang(self, label):
        self.cfg["language"] = self._lang_map.get(label, "auto")
        save_config(self.cfg)
        if self.engine:
            self.engine.cfg = self.cfg

    def _prokin(self, mode):
        if not self.last_text:
            self.status.config(text="Nothing transcribed yet — speak first")
            return
        label = "Text Message" if mode == "text_message" else "Email"
        self.status.config(text=f"Rewriting as {label}... (~30s on CPU, faster with GPU)")
        self.root.update_idletasks()

        def run():
            try:
                lang = self.cfg.get("language", "auto")
                if lang == "auto":
                    lang = "en"
                v1, v2 = self.llm_engine.prokin_rewrite(self.last_text, mode, lang)
                events.put(("prokin", (label, v1, v2)))
            except Exception as e:
                events.put(("status", f"Rewrite error: {e}"))

        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, val = events.get_nowait()
                if kind == "status":
                    self.status.config(text=val)
                elif kind == "text":
                    self.last_text = val
                    self.box.config(state="normal")
                    self.box.delete("1.0", "end")
                    self.box.insert("1.0", val)
                    self.box.config(state="disabled")
                elif kind == "llm_ready":
                    self.status.config(text="Ready — hold Right Ctrl")
                elif kind == "prokin":
                    label, v1, v2 = val
                    open_prokin_window(self.root, label, v1, v2)
                    self.status.config(text="Ready — hold Right Ctrl")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def copy_last(self):
        if self.last_text:
            try:
                pyperclip.copy(self.last_text)
                self.status.config(text="Copied to clipboard")
            except Exception:
                self.status.config(text="Copy failed")
        else:
            self.status.config(text="Nothing to copy yet")

    def clear(self):
        self.last_text = ""
        self.box.config(state="normal")
        self.box.delete("1.0", "end")
        self.box.config(state="disabled")
        self.status.config(text="Cleared")

    def on_close(self):
        if self.engine:
            self.engine.close()
        self.root.destroy()


# ── First-run setup window ────────────────────────────────────────────────────
class SetupWindow:
    def __init__(self, root, cfg):
        self.root = root
        self.cfg  = cfg

        root.title("Aria Dictation — First Time Setup")
        root.geometry("480x400")
        root.resizable(False, False)
        root.attributes("-topmost", True)

        tk.Label(root, text="Welcome to Aria Dictation",
                 font=("Segoe UI", 14, "bold")).pack(pady=(24, 8))

        msg = (
            "Two AI models need to download on first launch:\n\n"
            "  • Speech recognition (Whisper small):    ~480 MB\n"
            "  • Language AI for rewrites (Phi-3.5):    ~2.2 GB\n\n"
            "Total: ~2.7 GB — downloaded once, stored on your PC.\n"
            "After this, the app works 100% offline forever.\n"
            "No internet, no accounts, no API keys — ever.\n\n"
            "Make sure you have a stable internet connection,\n"
            "then click Start Download."
        )
        tk.Label(root, text=msg, font=("Segoe UI", 10),
                 justify="left").pack(padx=30, pady=4)

        self.progress_label = tk.Label(root, text="", font=("Segoe UI", 9), fg="#555")
        self.progress_label.pack(pady=(8, 2))

        self.bar = ttk.Progressbar(root, length=400, mode="determinate")
        self.bar.pack(pady=4)

        self.btn = tk.Button(root, text="Start Download",
                             font=("Segoe UI", 11, "bold"),
                             bg="#1a6bb5", fg="white", command=self._start)
        self.btn.pack(pady=16)

    def _start(self):
        self.btn.config(state="disabled")
        threading.Thread(target=self._download, daemon=True).start()

    def _update(self, msg, pct):
        self.progress_label.config(text=msg)
        self.bar["value"] = pct
        self.root.update_idletasks()

    def _download(self):
        try:
            self._update("Downloading speech model (Whisper ~480 MB)...", 5)
            from faster_whisper import WhisperModel
            WhisperModel(
                WHISPER_MODEL_SIZE, device="cpu", compute_type="int8",
                download_root=str(WHISPER_CACHE)
            )
            self._update("Speech model ready.", 45)

            self._update("Downloading language AI (Phi-3.5 mini ~2.2 GB)...", 50)
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id=LLM_REPO,
                filename=LLM_FILENAME,
                local_dir=str(MODELS_DIR)
            )
            self._update("All models ready! Launching app...", 100)

            self.cfg["setup_complete"] = True
            save_config(self.cfg)
            self.root.after(1200, self._launch_app)

        except Exception as e:
            self._update(f"Download failed: {e}", 0)
            self.btn.config(state="normal", text="Retry")

    def _launch_app(self):
        for w in self.root.winfo_children():
            w.destroy()
        self.root.geometry("340x330")
        self.root.resizable(True, True)
        App(self.root, self.cfg)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg  = load_config()
    root = tk.Tk()
    if not cfg.get("setup_complete") or not LLM_PATH.exists():
        SetupWindow(root, cfg)
    else:
        App(root, cfg)
    root.mainloop()
