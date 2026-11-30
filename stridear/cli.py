# SPDX-License-Identifier: Apache-2.0
"""stridear download | generate  (--backbone krea | helios | longlive)."""
import argparse
import json
import os
import sys

from .video import FPS, LONGLIVE_FPS, blocks_for_seconds, fps, frames_for_blocks, write_mp4  # noqa: F401  (also used via cli)
from .weights import download

H_DEFAULT = 36  # Krea: 426 frames (26.6 s at 16 fps); Helios: 1185 frames (74 s). The tested length.
BACKBONES = ("krea", "helios", "longlive")
# LongLive-2.0: blocks of 8 latent frames = 32 video frames at 24 fps; 24 blocks = 765 frames = 31.9 s, the tested length
LONGLIVE_H_DEFAULT, LONGLIVE_K_DEFAULT = 24, 2


def h_default(backbone):
    return LONGLIVE_H_DEFAULT if backbone == "longlive" else H_DEFAULT

EXAMPLES = os.path.join(os.path.dirname(__file__), "assets", "examples.json")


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


def generate_helios(a):
    import imageio.v2 as imageio
    import torch
    from . import engine
    from .schedule import max_draft_run, uniform_k
    anchors = uniform_k(a.k, a.blocks)
    print(f"target chunks (k={a.k}): {anchors}; longest drafter run {max_draft_run(anchors, a.blocks)}")
    e = engine.load("helios", a.weights, prompts=[a.prompt])
    v = e.generate(a.prompt, k=a.k, blocks=a.blocks, seed=a.seed)
    latents, frames, secs = v.latents, v.frames, v.seconds
    imageio.mimwrite(a.out, list(frames), fps=16, quality=7)
    print(f"{a.out}: {len(frames)} frames ({len(frames) / FPS:.1f} s of video), generated in {secs:.1f} s; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    if a.save_latents:
        torch.save(latents.cpu(), os.path.splitext(a.out)[0] + ".latents.pt")


def generate_longlive(a):
    import imageio.v2 as imageio
    import torch
    from . import engine
    from .schedule import max_draft_run, uniform_k
    anchors = uniform_k(a.k, a.blocks)
    print(f"target blocks (k={a.k}): {anchors}; longest drafter run {max_draft_run(anchors, a.blocks)}; KV cache: {a.kv_mode}")
    e = engine.load("longlive", a.weights, attention=a.attention)
    print(f"attention backend: {e.attention} on {torch.cuda.get_device_name(0)}")
    e.generate(a.prompt, k=1, blocks=2, seed=a.seed, kv_mode=a.kv_mode, decode=False)      # 2-block warm-up (kernels, allocator)
    v = e.generate(a.prompt, k=a.k, blocks=a.blocks, seed=a.seed, kv_mode=a.kv_mode)
    latents, frames, secs, block_s = v.latents, v.frames, v.seconds, v.block_seconds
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
    from . import engine
    from .backbones.krea.loader import cached_prompt_embeds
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
    e = engine.load("krea", a.weights, attention=a.attention, text_encoder=embeds is None)   # loaded now, or not at all
    print(f"attention backend: {e.attention} on {torch.cuda.get_device_name(0)}; {a.steps} denoising steps")
    v = e.generate(a.prompt, k=a.k, blocks=a.blocks, seed=a.seed, prompt_embeds=embeds, steps=a.steps, start_image=image,
                   input_video=a.video, strength=a.strength)
    if a.video:
        print(f"video-to-video from {a.video} at strength {a.strength}: {v.blocks} blocks, "
              f"target blocks {v.anchors}")
    n = write_mp4(v.frames, a.out)
    print(f"{a.out}: {n} frames ({n / FPS:.1f} s of video), generated in {v.seconds:.1f} s; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    if a.save_latents:
        torch.save(v.latents.cpu(), os.path.splitext(a.out)[0] + ".latents.pt")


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
