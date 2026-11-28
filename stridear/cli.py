# SPDX-License-Identifier: Apache-2.0
"""stridear download | generate  (--backbone krea | helios | longlive)."""
import argparse
import json
import os
import sys
import time

H_DEFAULT = 36  # Krea: 426 frames (26.6 s at 16 fps); Helios: 1185 frames (74 s). The tested length.
FPS = 16
BACKBONES = ("krea", "helios", "longlive")
# LongLive-2.0: blocks of 8 latent frames = 32 video frames at 24 fps; 24 blocks = 765 frames = 31.9 s, the tested length
LONGLIVE_H_DEFAULT, LONGLIVE_FPS, LONGLIVE_K_DEFAULT = 24, 24, 2


def h_default(backbone):
    return LONGLIVE_H_DEFAULT if backbone == "longlive" else H_DEFAULT


def fps(backbone):
    return LONGLIVE_FPS if backbone == "longlive" else FPS
EXAMPLES = os.path.join(os.path.dirname(__file__), "examples.json")


def frames_for_blocks(backbone, blocks):
    """Frames in the output video. Krea: 12 per block, minus 6 trimmed from the first block. Helios: 33 per chunk,
    trimmed to 4n + 1 as in HeliosPipeline."""
    if backbone == "helios":
        return (33 * blocks - 1) // 4 * 4 + 1
    if backbone == "longlive":
        return 32 * blocks - 3
    return 12 * blocks - 6


def blocks_for_seconds(backbone, seconds):
    """The block count whose video length is closest to the requested seconds (at least 1 block)."""
    return min(range(1, 1000), key=lambda h: abs(frames_for_blocks(backbone, h) / fps(backbone) - seconds))


def load_example(name):
    with open(EXAMPLES) as f:
        examples = json.load(f)
    if name not in examples:
        sys.exit(f"unknown example {name!r}; choose one of: {', '.join(examples)}")
    return examples[name]


def resolve(a):
    """Fill the generate options from --example and --seconds; flags given on the command line win."""
    ex = load_example(a.example) if a.example else {}
    if ex and a.backbone and a.backbone != ex["backbone"]:
        sys.exit(f"example {a.example!r} is a {ex['backbone']} example; drop --backbone or pick another example")
    a.backbone = a.backbone or ex.get("backbone", "krea")
    a.prompt = a.prompt or ex.get("prompt")
    if not a.prompt:
        sys.exit("give --prompt or --example (stridear examples lists them)")
    a.seed = ex.get("seed", 42) if a.seed is None else a.seed
    a.k = ex.get("k", LONGLIVE_K_DEFAULT if a.backbone == "longlive" else 7) if a.k is None else a.k
    if a.seconds is not None:
        a.blocks = blocks_for_seconds(a.backbone, a.seconds)
    elif a.blocks is None:
        a.blocks = ex.get("blocks", h_default(a.backbone))
    if not 1 <= a.k <= a.blocks:
        sys.exit(f"--k {a.k} needs at least {a.k} blocks, but this video has {a.blocks}; lower --k or make the video longer")
    n, f = frames_for_blocks(a.backbone, a.blocks), fps(a.backbone)
    tested = "" if a.blocks in (h_default(a.backbone), 12) or a.backbone != "longlive" and a.blocks == H_DEFAULT else f" (the tested length is {h_default(a.backbone)} blocks)"
    if getattr(a, "video", None):
        print(f"{a.backbone}: up to {a.blocks} blocks ({n / f:.1f} s); the input video's length sets the final length; k={a.k}, seed={a.seed}")
    else:
        print(f"{a.backbone}: {a.blocks} blocks = {n} frames = {n / f:.1f} s at {f} fps{tested}; k={a.k}, seed={a.seed}")
    return a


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


def write_mp4(frames, path, fps=16):
    import imageio
    import torch
    vid = (torch.cat(frames, dim=1)[0].permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()
    imageio.mimwrite(path, list(vid), fps=fps, codec="libx264", quality=7)
    return vid.shape[0]


def run(models, prompt, k, blocks, seed, embeds=None, steps=5, start_image=None, input_video=None, strength=0.8):
    """Generate one video; returns (session, frames, generation seconds)."""
    from .model_krea import StrideARSession
    from .schedule import uniform_k
    frames = []

    def on_frames(pixels, event):
        event.synchronize()
        frames.append(pixels.cpu().add_(1.0).mul_(0.5).clamp_(0.0, 1.0))

    # with an input video the block count is known only after it is read, so the schedule is built from it then
    anchors = (lambda h: uniform_k(min(k, h), h)) if input_video else uniform_k(k, blocks)
    sess = StrideARSession(models, prompt, seed, blocks, anchors, prompt_embeds=embeds, num_denoising_steps=steps,
                         frame_callback=on_frames, start_image=start_image, input_video=input_video, strength=strength)
    t = time.perf_counter()
    sess.generate()
    return sess, frames, time.perf_counter() - t


def run_helios(model, prompt, k, chunks, seed):
    """Generate one Helios video; returns (latents, uint8 frames, generation seconds)."""
    from .schedule import uniform_k
    t = time.perf_counter()
    latents, frames, _ = model.generate(prompt, uniform_k(k, chunks), chunks, seed)
    return latents, frames, time.perf_counter() - t


def generate_helios(a):
    import imageio.v2 as imageio
    import torch
    from .model_helios import HeliosStrideAR
    from .schedule import max_draft_run, uniform_k
    anchors = uniform_k(a.k, a.blocks)
    print(f"target chunks (k={a.k}): {anchors}; longest drafter run {max_draft_run(anchors, a.blocks)}")
    model = HeliosStrideAR(a.weights, [a.prompt])
    latents, frames, secs = run_helios(model, a.prompt, a.k, a.blocks, a.seed)
    imageio.mimwrite(a.out, list(frames), fps=16, quality=7)
    print(f"{a.out}: {len(frames)} frames ({len(frames) / FPS:.1f} s of video), generated in {secs:.1f} s; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    if a.save_latents:
        torch.save(latents.cpu(), os.path.splitext(a.out)[0] + ".latents.pt")


def run_longlive(models, prompt, k, blocks, seed, kv_mode="shared", decode=True):
    """Generate one LongLive video; returns (latents, uint8 frames, generation seconds, per-block seconds)."""
    from .model_longlive import LongLiveStrideAR
    from .schedule import uniform_k
    engine = models.engine if hasattr(models, "engine") else LongLiveStrideAR(models, kv_mode=kv_mode)
    models.engine = engine
    engine.kv_mode = kv_mode
    t = time.perf_counter()
    latents, frames, block_s = engine.generate(prompt, uniform_k(k, blocks) if k > 0 else set(), blocks, seed, decode=decode)
    return latents, frames, time.perf_counter() - t, block_s


def generate_longlive(a):
    import imageio.v2 as imageio
    import torch
    from .model_longlive import Models
    from .schedule import max_draft_run, uniform_k
    anchors = uniform_k(a.k, a.blocks)
    print(f"target blocks (k={a.k}): {anchors}; longest drafter run {max_draft_run(anchors, a.blocks)}; KV cache: {a.kv_mode}")
    models = Models(a.weights, attention=a.attention)
    print(f"attention backend: {models.attention} on {torch.cuda.get_device_name(0)}")
    run_longlive(models, a.prompt, 1, 2, a.seed, kv_mode=a.kv_mode, decode=False)      # 2-block warm-up (kernels, allocator)
    latents, frames, secs, block_s = run_longlive(models, a.prompt, a.k, a.blocks, a.seed, kv_mode=a.kv_mode)
    imageio.mimwrite(a.out, list(frames), fps=LONGLIVE_FPS, quality=7)
    diffusion = sum(block_s)
    print(f"{a.out}: {len(frames)} frames ({len(frames) / LONGLIVE_FPS:.1f} s of video), generated in {secs:.1f} s "
          f"({diffusion:.1f} s diffusion = {len(frames) / diffusion:.1f} fps, {secs - diffusion:.1f} s VAE decode and frame conversion); "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    if a.save_latents:
        torch.save(latents.cpu(), os.path.splitext(a.out)[0] + ".latents.pt")


def list_examples():
    with open(EXAMPLES) as f:
        for name, e in json.load(f).items():
            print(f"{name:12s} {e['backbone']:7s} k={e['k']} seed={e['seed']:<7d} {e['prompt'][:70]}")


def generate(a):
    a = resolve(a)
    if a.backbone == "helios":
        if a.attention or a.steps != 5 or a.image or a.video:
            sys.exit("--attention, --steps, --image and --video apply to the Krea backbone only")
        return generate_helios(a)
    if a.backbone == "longlive":
        if a.steps != 5 or a.image or a.video:
            sys.exit("--steps, --image and --video apply to the Krea backbone only")
        return generate_longlive(a)
    import torch
    from .model_krea import Models, cached_prompt_embeds
    from .schedule import max_draft_run, uniform_k
    torch.set_grad_enabled(False)
    if a.image and a.video:
        sys.exit("give --image or --video, not both")
    if a.image and not os.path.exists(a.image):
        sys.exit(f"start image not found: {a.image}")
    if a.video and not os.path.exists(a.video) and not a.video.startswith(("http://", "https://")):
        sys.exit(f"input video not found: {a.video}")
    if not a.video:        # with an input video the schedule depends on its length; it is printed after generation
        anchors = uniform_k(a.k, a.blocks)
        print(f"target blocks (k={a.k}): {anchors}; longest drafter run {max_draft_run(anchors, a.blocks)}")
    image = None
    if a.image:
        from PIL import Image
        image = Image.open(a.image).convert("RGB")
        print(f"start image: {a.image} ({image.size[0]}x{image.size[1]}, resized to 832x480)")
    embeds = cached_prompt_embeds(a.prompt)   # built-in example prompts: no text encoder to fetch or load
    models = Models(a.weights, attention=a.attention, text_encoder=embeds is None)
    print(f"attention backend: {models.attention} on {torch.cuda.get_device_name(0)}; {a.steps} denoising steps")
    sess, frames, secs = run(models, a.prompt, a.k, a.blocks, a.seed, embeds=embeds, steps=a.steps, start_image=image,
                             input_video=a.video, strength=a.strength)
    if a.video:
        print(f"video-to-video from {a.video} at strength {a.strength}: {sess.num_blocks} blocks, "
              f"target blocks {sorted(sess.anchors)}")
    n = write_mp4(frames, a.out)
    print(f"{a.out}: {n} frames ({n / FPS:.1f} s of video), generated in {secs:.1f} s; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    if a.save_latents:
        torch.save(sess.all_latents[:, :sess.current_start_frame].cpu(), os.path.splitext(a.out)[0] + ".latents.pt")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stridear")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="fetch the backbone's weights from Hugging Face")
    d.add_argument("--backbone", choices=BACKBONES, default="krea")
    d.add_argument("--weights", default="weights")
    d.add_argument("--all", action="store_true", help="Krea: also fetch the 11 GB text encoder now; otherwise it is "
                   "fetched the first time a prompt that is not a built-in example needs it")
    g = sub.add_parser("generate", help="text to video with StrideAR")
    g.add_argument("--prompt", help="text prompt (or use --example)")
    g.add_argument("--example", help="a prompt from the curated set, with its backbone, seed and k (see: stridear examples)")
    g.add_argument("--backbone", choices=BACKBONES, help="default krea")
    g.add_argument("--k", type=int, help="number of target blocks (target budget); default 7 (longlive: 2)")
    length = g.add_mutually_exclusive_group()
    length.add_argument("--seconds", type=float, help="video length in seconds, rounded to whole blocks")
    length.add_argument("--blocks", type=int,
                        help=f"exact video length in blocks (Krea: 3 latent frames each; Helios: 33-frame chunks; LongLive: 8 latent "
                             f"frames = 32 video frames); default {H_DEFAULT} (longlive: {LONGLIVE_H_DEFAULT})")
    g.add_argument("--seed", type=int, help="default 42")
    g.add_argument("--weights", default="weights")
    g.add_argument("--out", default="stridear.mp4")
    g.add_argument("--save-latents", action="store_true")
    g.add_argument("--image", help="Krea: image-to-video; the video continues from this image (resized to 832x480)")
    g.add_argument("--video", help="Krea: video-to-video; the output follows this video (resized to 832x480; its length "
                                    "caps the output length)")
    g.add_argument("--strength", type=float, default=0.8,
                   help="Krea video-to-video: how far to move from the input video, 0 to 1 (default 0.8, as Krea's demo)")
    g.add_argument("--attention", choices=["auto", "fa2", "fa3", "fa4"],
                   help="Krea, LongLive: attention kernel; default auto (FlashAttention 3 on Hopper, 4 on Blackwell)")
    g.add_argument("--kv-mode", choices=["shared", "replay", "window"], default="shared",
                   help="LongLive: how the target sees drafted blocks; shared (one KV cache, default and fastest), replay "
                        "(separate caches, the target re-encodes every drafted block), window (re-encodes the last 3)")
    g.add_argument("--steps", type=int, default=5, help="Krea: denoising steps per block; default 5, the tested setting")
    sub.add_parser("examples", help="list the curated prompts")
    a = ap.parse_args(argv)
    if a.cmd == "download":
        download(a.weights, a.backbone, a.all)
    elif a.cmd == "examples":
        list_examples()
    else:
        generate(a)


if __name__ == "__main__":
    sys.exit(main())
