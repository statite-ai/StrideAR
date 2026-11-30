# SPDX-License-Identifier: Apache-2.0
"""Fetching the weights from Hugging Face (`stridear download`, and Krea's text encoder on first need)."""
import os
import sys
import time


def _hub(fn, *args, **kw):
    """Call a Hugging Face download, waiting out rate limits (anonymous downloads from shared cloud IPs get them)."""
    from huggingface_hub.errors import HfHubHTTPError
    for attempt in range(6):
        try:
            return fn(*args, **kw)
        except HfHubHTTPError as e:
            if getattr(e.response, "status_code", None) != 429 or attempt == 5:
                if getattr(e.response, "status_code", None) == 429:
                    sys.exit("Hugging Face is rate-limiting this machine's IP. Log in with `hf auth login` "
                             "(a free account is enough) or set HF_TOKEN, then run the download again.")
                raise
            wait = 60 * (attempt + 1)
            print(f"Hugging Face rate limit; retrying in {wait} s (log in with `hf auth login` to avoid this)", flush=True)
            time.sleep(wait)


STALL_SECONDS = 120  # the fast transfer has frozen mid-download on cloud GPUs; after this long with no bytes, use HTTP


def _disk_bytes(*dirs):
    n = 0
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                try:
                    n += os.stat(os.path.join(root, f)).st_blocks * 512
                except OSError:
                    pass
    return n


def download(weights, backbone="krea", everything=False):
    """Fetch the weights with Hugging Face's fast (Xet) transfer; if it stops writing, finish over plain HTTP."""
    import glob
    import multiprocessing
    os.makedirs(weights, exist_ok=True)
    if os.environ.get("HF_HUB_DISABLE_XET", "0").lower() in ("1", "true", "yes", "on"):
        return _fetch(weights, backbone, everything)
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import constants
    xet = os.environ.get("HF_XET_CACHE") or os.path.join(constants.HF_HOME, "xet")
    child = multiprocessing.get_context("spawn").Process(target=_fetch, args=(weights, backbone, everything))
    child.start()
    seen, since = -1, time.time()
    while child.is_alive():
        child.join(5)
        now = _disk_bytes(weights, xet)
        if now != seen:
            seen, since = now, time.time()
        elif time.time() - since > STALL_SECONDS:
            child.kill()
            child.join()
            break
    else:
        if child.exitcode:
            sys.exit(child.exitcode)
        return
    print(f"the fast transfer wrote nothing for {STALL_SECONDS} s; finishing over plain HTTP (finished files are kept)", flush=True)
    for f in glob.glob(os.path.join(weights, "**", "*.incomplete"), recursive=True):
        os.remove(f)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    _fetch(weights, backbone, everything)


T5 = "models_t5_umt5-xxl-enc-bf16.pth"


def fetch_text_encoder(weights):
    """Krea's text encoder (11 GB) is fetched the first time a prompt needs it; the built-in examples do not."""
    if not os.path.exists(os.path.join(weights, "Wan2.1-T2V-1.3B", T5)):
        print("fetching the text encoder (11 GB, once); the built-in example prompts run without it", flush=True)
        _fetch(weights, "krea-text-encoder")   # in this process: it may be running inside ComfyUI


def _fetch(weights, backbone, everything=False):
    """Download every piece at once, and only the files the pipeline reads."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download, snapshot_download

    def one(repo, name, to):
        return lambda: _hub(hf_hub_download, repo, name, local_dir=to)

    def many(repo, to, **kw):
        return lambda: _hub(snapshot_download, repo, local_dir=to, **kw)

    def krea_drafter():
        dst = os.path.join(weights, "self_forcing_dmd.pt")
        if not os.path.exists(dst):
            os.replace(_hub(hf_hub_download, "gdhe17/Self-Forcing", "checkpoints/self_forcing_dmd.pt", local_dir=weights), dst)

    if backbone == "helios":
        # Helios-Distilled reuses Helios-Base's text encoder, tokenizer and VAE, so only its transformer is fetched
        jobs = [many("BestWishYsh/Helios-Base", os.path.join(weights, "Helios-Base"), ignore_patterns=["transformer_init/*"]),
                many("BestWishYsh/Helios-Distilled", os.path.join(weights, "Helios-Distilled"),
                     ignore_patterns=["transformer_ode/*", "text_encoder/*", "tokenizer/*", "vae/*"])]
    elif backbone == "longlive":
        # target: the 4-step generator; drafter: the same generator with the 2-step DMD LoRA merged, published in BF16
        # inside NVIDIA's NVFP4 2-step repository as model_te.pt; base: Wan2.2-TI2V-5B (VAE, T5, tokenizer, config)
        wan = os.path.join(weights, "wan_models", "Wan2.2-TI2V-5B")
        jobs = [one("Efficient-Large-Model/LongLive-2.0-5B", "model_bf16.pt", os.path.join(weights, "LongLive-2.0-5B")),
                one("Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S2", "model_te.pt", os.path.join(weights, "LongLive-2.0-5B-S2")),
                many("Wan-AI/Wan2.2-TI2V-5B", wan, allow_patterns=[
                    "Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "config.json", "configuration.json",
                    "diffusion_pytorch_model*", "google/umt5-xxl/*"])]
    else:
        # the 14B and 1.3B transformers are built from config.json and filled from the two checkpoints, so Wan's own
        # 1.3B weights are not fetched; the Wan folder supplies the tokenizer, the VAE and (with --all, or on the
        # first prompt that is not a built-in example) the text encoder
        wan = ["config.json", "Wan2.1_VAE.pth", "google/umt5-xxl/*"] + ([T5] if everything or backbone == "krea-text-encoder" else [])
        jobs = [many("Wan-AI/Wan2.1-T2V-1.3B", os.path.join(weights, "Wan2.1-T2V-1.3B"), allow_patterns=wan)]
        if backbone == "krea":
            jobs += [one("krea/krea-realtime-video", "krea-realtime-video-14b.safetensors", weights), krea_drafter,
                     one("Wan-AI/Wan2.1-T2V-14B", "config.json", os.path.join(weights, "Wan2.1-T2V-14B"))]
    with ThreadPoolExecutor(len(jobs)) as pool:
        for r in [pool.submit(j) for j in jobs]:
            r.result()
    print(f"weights ready in {weights}")
