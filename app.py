"""
Hebrew + Arabic speech-to-text on Modal, scale-to-zero on one GPU.

  Hebrew: ivrit-ai/whisper-large-v3-turbo-ct2 (faster-whisper, CTranslate2)
  Arabic: CohereLabs/cohere-transcribe-arabic-07-2026 (transformers)

Both open-weight models are baked into the image at build time, so a cold
start loads weights from local disk instead of downloading them.

Deploy (the Arabic model is gated, auto-approved: the Hugging Face account
behind HF_TOKEN must have accepted its terms):

    HF_TOKEN=... modal deploy app.py

Try one file:

    modal run app.py --path clip.ogg --language he

Call the deployed class from other Python code:

    ASR = modal.Cls.from_name("he-ar-transcribe", "ASR")
    ASR().transcribe.remote(audio_bytes, ".ogg", "ar")
"""

import os
import time

import modal

APP_NAME = "he-ar-transcribe"
AR_MODEL = "CohereLabs/cohere-transcribe-arabic-07-2026"
HE_MODEL = "ivrit-ai/whisper-large-v3-turbo-ct2"
HF_HOME = "/models"
SR = 16_000

PINNED = [
    "torch==2.13.0",
    "transformers==5.14.1",
    "faster-whisper==1.2.1",
    "ctranslate2==4.8.1",
    "librosa==0.11.0",
    "soundfile==0.14.0",
    "sentencepiece==0.2.2",
    "protobuf==7.35.1",
    "accelerate==1.14.0",
    "numpy==2.4.6",
    "av==18.0.0",  # newer PyAV drops an argument faster-whisper 1.2.1 passes
    "huggingface_hub",
]


def _download_weights():
    from huggingface_hub import snapshot_download

    snapshot_download(AR_MODEL, token=os.environ.get("HF_TOKEN"))
    snapshot_download(HE_MODEL)


# The Hugging Face token is read from the deployer's environment at build time
# only. It is never written to this repository.
_hf_secret = (
    modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})
    if modal.is_local() and os.environ.get("HF_TOKEN")
    else modal.Secret.from_dict({})
)

image = (
    # ctranslate2 4.x on GPU needs the CUDA 12 + cuDNN 9 runtime libraries.
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    # gcc: triton (used by torch for some GPU ops) compiles a small helper at run time.
    .apt_install("ffmpeg", "libsndfile1", "gcc")
    .uv_pip_install(*PINNED)
    .env({"HF_HOME": HF_HOME})
    .run_function(_download_weights, secrets=[_hf_secret], timeout=30 * 60)
)

app = modal.App(APP_NAME, image=image)


def _is_hebrew(language: str) -> bool:
    return (language or "").lower() in ("he", "iw", "heb", "hebrew")


@app.cls(
    gpu="L4",              # 24 GB: both models (~4.1 GB + ~1.6 GB) fit with room
    scaledown_window=120,  # idle seconds before scaling to zero
    timeout=30 * 60,
    max_containers=1,      # personal-scale load; also a cost cap
)
class ASR:
    @modal.enter()
    def load(self):
        import torch
        from faster_whisper import WhisperModel
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        t0 = time.monotonic()
        self.whisper = WhisperModel(HE_MODEL, device="cuda", compute_type="float16")
        self.processor = AutoProcessor.from_pretrained(AR_MODEL)
        # The checkpoint is bfloat16 but its config sets no dtype; without an
        # explicit dtype, transformers upcasts to float32 and doubles memory.
        self.model = CohereAsrForConditionalGeneration.from_pretrained(
            AR_MODEL, device_map="cuda", dtype=torch.bfloat16
        )
        self.load_s = round(time.monotonic() - t0, 3)

    def _hebrew(self, path: str) -> str:
        segments, _ = self.whisper.transcribe(path, language="he", vad_filter=True)
        return "\n".join(s.text.strip() for s in segments if s.text.strip())

    def _arabic(self, path: str) -> str:
        from transformers.audio_utils import load_audio

        audio = load_audio(path, sampling_rate=SR)  # resamples and downmixes
        inputs = self.processor(audio, sampling_rate=SR, return_tensors="pt", language="ar")
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        out = self.model.generate(**inputs, max_new_tokens=4096)
        # Long audio comes back as a batch of ~30 s chunks, one row each:
        # decode every row, or everything after the first chunk is lost.
        rows = out if getattr(out, "ndim", 1) > 1 else [out]
        parts = [self.processor.decode(r, skip_special_tokens=True).strip() for r in rows]
        return " ".join(p for p in parts if p).strip()

    @modal.method()
    def transcribe(self, audio: bytes, suffix: str = ".ogg", language: str = "he") -> dict:
        import tempfile

        if not suffix.startswith(".") or len(suffix) > 9:
            suffix = ".ogg"
        with tempfile.NamedTemporaryFile(suffix=suffix) as f:
            f.write(audio)
            f.flush()
            t0 = time.monotonic()
            text = self._hebrew(f.name) if _is_hebrew(language) else self._arabic(f.name)
        return {"text": text, "infer_s": round(time.monotonic() - t0, 3), "load_s": self.load_s}


@app.local_entrypoint()
def main(path: str, language: str = "he"):
    with open(path, "rb") as f:
        audio = f.read()
    result = ASR().transcribe.remote(audio, os.path.splitext(path)[1], language)
    print(result["text"])
    print(f"\n[inference {result['infer_s']} s, model load {result['load_s']} s]")
