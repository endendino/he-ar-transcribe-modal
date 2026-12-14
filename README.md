# he-ar-transcribe-modal

Speech-to-text for short Hebrew and Arabic voice messages, served on [Modal](https://modal.com) from one GPU that scales to zero when idle.

| Language | Model | Runtime |
|---|---|---|
| Hebrew | [ivrit-ai/whisper-large-v3-turbo-ct2](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2) | faster-whisper (CTranslate2), float16, voice-activity filter on |
| Arabic | [CohereLabs/cohere-transcribe-arabic-07-2026](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026) | transformers, bfloat16 |

Both models are open-weight. They are downloaded into the image at build time, so a cold start reads weights from local disk.

## Status

Written for a personal, low-volume use: a few to a few dozen clips a day. The same model code runs today on a laptop. **This Modal version has not been deployed yet**, so the image build, GPU fit and cold-start times are untested.

## Use

The Arabic model is gated (approved automatically): the Hugging Face account behind `HF_TOKEN` must accept its terms first. The token is read from your environment at build time and is not stored in the repository.

```bash
HF_TOKEN=... modal deploy app.py
modal run app.py --path clip.ogg --language he   # or --language ar
```

From other Python code:

```python
import modal
ASR = modal.Cls.from_name("he-ar-transcribe", "ASR")
print(ASR().transcribe.remote(open("clip.ogg", "rb").read(), ".ogg", "ar")["text"])
```

## Settings worth knowing

- `gpu="L4"`: 24 GB holds both models with room to spare.
- `scaledown_window=120`: seconds a warm container stays up after the last request. Raise it for faster replies, lower it for lower cost.
- `max_containers=1`: a cost cap; requests queue instead of starting a second GPU.

## Two pitfalls this code avoids

- **Arabic precision.** The checkpoint is bfloat16, but its config names no dtype, so `from_pretrained` silently upcasts it to float32 and doubles the memory. The code loads it as bfloat16 explicitly.
- **Arabic long audio.** The model returns clips longer than about 30 s as several rows, one per chunk. Decoding only the first row silently drops everything after the first chunk, so the code decodes every row and joins them.

## License

MIT for this code. The models carry their own licenses; see their model cards.
