# SPDX-License-Identifier: Apache-2.0
"""stridear-benchmark: generation time per video, and a bitwise check against the reference latents.

Krea Realtime: SHA-256 of the committed latents (bf16, [1, 108, 16, 60, 104]) for four prompts at seed 42, H=36.
Helios: SHA-256 of the latents for two HeliosBench prompts at seed 115000 + prompt index, H=36.
LongLive-2.0: SHA-256 of the latents for five prompts at seed 42, 12 and 24 blocks, shared KV cache.
All were produced on one H100 80GB with FlashAttention 3; the Krea and Helios ones equal the outputs behind the paper's
results.
The bitwise check applies to that configuration only (Hopper, FlashAttention 3, 5 steps). Other GPUs and attention
backends compute the same model with different kernels: their latents differ in the last bits, so the benchmark
reports their hashes and times without a pass/fail verdict.
"""
import argparse
import hashlib
import json
import sys

# MovieGenVideoBench prompt-list indices used for the check, and their text
PROMPTS = {
    1: "Several giant wooly mammoths approach treading through a snowy meadow, their long wooly fur lightly blows in the wind as they walk, snow covered trees and dramatic snow capped mountains in the distance, mid afternoon light with wispy clouds and a sun high in the distance creates a warm glow, the low camera view is stunning capturing the large furry mammal with beautiful photography, depth of field.",
    2: "A movie trailer featuring the adventures of the 30 year old space man wearing a red wool knitted motorcycle helmet, blue sky, salt desert, cinematic style, shot on 35mm film, vivid colors.",
    4: "Animated scene features a close-up of a short fluffy monster kneeling beside a melting red candle. The art style is 3D and realistic, with a focus on lighting and texture. The mood of the painting is one of wonder and curiosity, as the monster gazes at the flame with wide eyes and open mouth. Its pose and expression convey a sense of innocence and playfulness, as if it is exploring the world around it for the first time. The use of warm colors and dramatic lighting further enhances the cozy atmosphere of the image.",
    5: "A gorgeously rendered papercraft world of a coral reef, rife with colorful fish and sea creatures.",
}
SEED, BLOCKS = 42, 36
REFERENCE = {  # (k, prompt index) -> sha256 of the latents
    (2, 1): "d45cc25c6055358ed1512e47457478a20d4f39a30929e53c98be50b1eb5539dd",
    (2, 2): "a047a38982fab0873d53313ae9713b9301ad546c2fa6b0d743e22f4f44daec9b",
    (2, 4): "aec4a46950f61d3b4de1548d0831b6ffe7d61e6d48e8565fd5ec2ccc5b915f2a",
    (2, 5): "0389bcd7450df067721c9f74824e76eca0bd94f9a257db74aa316438a00f5e01",
    (7, 1): "b26ae767755ef1e85102eaf4664f6be6b5c83104dc70f7df2babac66d085f5e8",
    (7, 2): "6aa86b8e2e1eda93fb8c760fc600668c58e2870ff08ecfc89319cda5121be842",
    (7, 4): "9595c96f1fbbb935411e8368e1093b27ada64fe34d21821c9f8ecf80ea34d8f8",
    (7, 5): "4a22521a4d270ec53eb752678f401ff1abba80ebb7c26170798b81f90284dee1",
    (9, 1): "aa4dad831f73912df095de4bca83d50f4d833e053d70c9baaaeacae404846681",
    (9, 2): "19dcca6931debd513d726983c1ec20ef090bfcd61f3579cdf587c34bffe34bba",
    (9, 4): "4956f5e0cabe0ef880a7e5a0a77b15f1a24a972687e8fe1be42cfecdda8e89a5",
    (9, 5): "b814af65b00603f82146d981a142c36625a687fe5ce47a684a23d168943810ea",
}


# Helios: HeliosBench prompt indices, seeds 115000 + index, 36 chunks of 33 frames
HELIOS_PROMPTS = {
    59: "A vibrant tropical fish swimming gracefully among colorful coral reefs in a clear, turquoise ocean. The fish has bright blue and yellow scales with a small, distinctive orange spot on its side, its fins moving fluidly. The coral reefs are alive with a variety of marine life, including small schools of colorful fish and sea turtles gliding by. The water is crystal clear, allowing for a view of the sandy ocean floor below. The reef itself is adorned with a mix of hard and soft corals in shades of red, orange, and green. The photo captures the fish from a slightly elevated angle, emphasizing its lively movements and the vivid colors of its surroundings. A close-up shot with dynamic movement.",
    81: "A hyper-realistic macro photograph capturing the intricate details of a dandelion, zooming in at an incredible speed to reveal a dream-like, abstract world. The petals are softly blurred, creating a mesmerizing effect that blends reality with fantasy. Each fiber and grain of pollen is vividly detailed, giving the image a surreal texture. The background fades into a gradient of soft pastel colors, enhancing the ethereal quality of the scene. The dandelion appears almost otherworldly, with its delicate structure and vibrant colors standing out against the blurred, abstract surroundings. A close-up shot with a dynamic zoom-in motion.",
}
HELIOS_SEED0, HELIOS_CHUNKS = 115000, 36
HELIOS_REFERENCE = {  # (k, prompt index) -> sha256 of the latents
    (7, 59): "a655a4699de5222a0e72eb4d7ac87a3a691efbd09ddc5ff87312ce8cd4268a42",
    (7, 81): "a737c7e67f86cf16be273ac38bd310235d7cf88bdb3c86e006ef84b50bcc33ea",
}


from .engine import latent_sha256  # noqa: E402,F401  (the hash this benchmark has always printed; it lives in engine now)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stridear-benchmark")
    ap.add_argument("--backbone", choices=["krea", "helios", "longlive"], default="krea")
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--k", type=int, nargs="+", default=None, help="default: 2 7 9 (Krea), 7 (Helios)")
    ap.add_argument("--json", default=None, help="write per-video results here")
    ap.add_argument("--save-mp4", default=None, help="Helios: also write each video here")
    ap.add_argument("--attention", choices=["auto", "fa2", "fa3", "fa4"], help="Krea: attention kernel; default auto")
    ap.add_argument("--steps", type=int, default=5, help="Krea: denoising steps per block; default 5")
    ap.add_argument("--save-latents", default=None, help="Krea: also save each video's latents (.pt) in this folder")
    a = ap.parse_args(argv)
    if a.backbone == "helios":
        return helios(a)
    if a.backbone == "longlive":
        return longlive(a)
    a.k = a.k or [2, 7, 9]

    import torch
    from . import engine
    torch.set_grad_enabled(False)
    from . import attention
    e = engine.load("krea", a.weights, attention=a.attention, text_encoder=True)
    env = attention.describe()
    settings = {"backbone": "krea", "blocks": BLOCKS, "seed": SEED, "steps": a.steps, "k": a.k,
                "lazy_target_kv": True, "skip_draft_on_anchors": True}
    is_reference = env["attention"] == "fa3" and env["compute_capability"].startswith("9.") and a.steps == 5
    print(f"{env['gpu']} (compute capability {env['compute_capability']}), attention {env['attention']}, "
          f"torch {env['versions']['torch']}, {a.steps} steps", flush=True)
    embeds = e.encode_prompts(list(PROMPTS.values()))
    e.generate(PROMPTS[1], k=a.k[0], blocks=BLOCKS, seed=SEED, prompt_embeds=embeds[PROMPTS[1]], steps=a.steps)   # warm-up (kernels, allocator)
    rows, failed = [], 0
    for k in a.k:
        for i, prompt in PROMPTS.items():
            v = e.generate(prompt, k=k, blocks=BLOCKS, seed=SEED, prompt_embeds=embeds[prompt], steps=a.steps)
            h, secs = v.latent_sha256(), v.seconds
            ref = REFERENCE.get((k, i)) if is_reference else None
            status = "n/a" if ref is None else ("MATCH" if h == ref else "MISMATCH")
            failed += status == "MISMATCH"
            rows.append({"k": k, "prompt": i, "seconds": round(secs, 2), "sha256": h, "bitwise": status})
            print(f"k={k} prompt {i}: {secs:6.1f} s  latents {status if is_reference else h[:12]}", flush=True)
            if a.save_latents:
                import os
                os.makedirs(a.save_latents, exist_ok=True)
                torch.save(v.latents.cpu(), os.path.join(a.save_latents, f"k{k}_prompt{i}.pt"))
            del v
            torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"environment": env, "settings": settings, "results": rows}, f, indent=1)
    if not is_reference:
        print("bitwise check: not applicable (the reference latents are for Hopper + FlashAttention 3 + 5 steps)")
        return 0
    print("bitwise check:", "FAILED" if failed else "all match")
    return 1 if failed else 0


# LongLive-2.0 5B: five Krea benchmark prompts (`cat` from the curated set) at seed 42; 12 blocks (15.9 s) and 24 blocks
# (31.9 s); target-only, StrideAR k = 2, 5, 7 (shared KV cache), drafter-only. Reference latents: H100 + FlashAttention 3.
LONGLIVE_PROMPTS = dict(PROMPTS)
LONGLIVE_PROMPTS[6] = ("A white and orange tabby cat is seen happily darting through a dense garden, as if chasing something. "
                       "Its eyes are wide and happy as it jogs forward, scanning the branches, flowers, and leaves as it walks. The "
                       "path is narrow as it makes its way between all the plants. The scene is captured from a ground-level angle, "
                       "following the cat closely, giving a low and intimate perspective. The image is cinematic with warm tones and "
                       "a grainy texture. The scattered daylight between the leaves and plants above creates a warm contrast, "
                       "accentuating the cat's orange fur. The shot is clear and sharp, with a shallow depth of field.")
LONGLIVE_BLOCKS = (12, 24)
LONGLIVE_REFERENCE = {  # (blocks, k, prompt index) -> sha256 of the latents; k = -1 target-only, 0 drafter-only
    (12, -1, 1): "58afc6e78f8f23167453eb936f3cf794f9295edfac0cd5da41aacd4c444f2790",
    (12, -1, 2): "c2ecbf99c61c4e8034421528b99aad008f690ce3ad515c951f72763bc6a098e7",
    (12, -1, 4): "648a739abbbd337acd8eb270be46c12907fd9ccc8aefd6eab3c03af276d5b113",
    (12, -1, 5): "7834cfec31085700c3d87c7b04d670f08d4c140c1fc998121a4932d3475e28f5",
    (12, -1, 6): "ddad5ab68117d6f1fede16929b133f292a46d1b41fee459a2391062564093189",
    (12, 2, 1): "416d5ea5e50fe142a26ebaeed02a5ded1673864f431ffa2dd65872963b01bcf6",
    (12, 2, 2): "d62a41fa74a3320af9fcb0d1c9ee27d40d8076344abc2374e4ed1d794b11216d",
    (12, 2, 4): "b39b776d3f355de29075d997d4686c56e3f5d919740309b407cdf1257633cbfb",
    (12, 2, 5): "80dde81d4a14c67108219a46a63193e098479c1255c86c05a82cc7d89974506b",
    (12, 2, 6): "72f549ab0edc559f7849b7b8bbfc81a213b4dbb052fbee31d9680e210db1010b",
    (12, 5, 1): "b4e306ae4472ac5051facf92a58c4d7fdc8b9c95b9842e4086ae3360bcd208db",
    (12, 5, 2): "6c8dc4289f422ae2b33e0b00e961e7b7f5516f53e066027b628fa4cac3d50ee3",
    (12, 5, 4): "3da3730a2a71f480fe4fca19cfd3818dbd2b2b7d3f376f286b62a68793f2ea55",
    (12, 5, 5): "770b4a450b940ca75112afa0856905e438bd943eda10b6bd2ebc14677da8b203",
    (12, 5, 6): "e1131e5c280d3977de5d0f83d5d983e9ef252f9ddaf3ba889c1f5606a7de07b2",
    (12, 7, 1): "2bcdc307edb559fd1c6ccd85b4dca0af272b4f8fb3090757de384a828796f190",
    (12, 7, 2): "fd492fb6b2708867c221013e5f295a7b2459e25ab2ed0eed21a4752cd9ce68bc",
    (12, 7, 4): "e4ef4c303830c7c8dd4ea8c71954d32efeaeb47a35967a19713ba6503e762011",
    (12, 7, 5): "066b94a389e933514abe23cf98a61ed2c4181e85c867eb0cdd6ea053edd07b67",
    (12, 7, 6): "c36bf0ce4d69808e0b7bde844e2a1e8cc68df63414088ae9b16b6bc5ebc3a7e5",
    (12, 0, 1): "2e4be1c894b6051e1d8e9d5234bf071477d1727c87f12392ba400e5f9c3f4085",
    (12, 0, 2): "502d40a8db1a7880574d2ee4dfb0a3a56906ff4c8e6393965146d5b275eaeaaa",
    (12, 0, 4): "a4572d297701a464067805081f09f4f42ae037a844dbd0bb2c9a88369c2ed07e",
    (12, 0, 5): "95c271853f5a5bf68db197de6c1da7c3c68aaf77d0fc53811d3ec2b7397e7a27",
    (12, 0, 6): "af16481331008c762ca332f6a07cc9e95fead6532fa9e808c24b6ba4c60ba7f3",
    (24, -1, 1): "3b651dbbfa65adee6dd0cc25c06365238261948c5dba4c55210306018b4a3792",
    (24, -1, 2): "6d7ecaa151b7fd6957bee0619f86631f492155afb62572a009093e39d5ae8cb9",
    (24, -1, 4): "7ba43ae063d8f7b968f7fa676c631c0f3b3af8bd68c2130051eca87f31118bb5",
    (24, -1, 5): "3653b7f694444f1dd79c5f037354ff1b8e02b0b0b94aefc83b1ecbf194add95d",
    (24, -1, 6): "ef5cbd0e58f7fe6a30c39b91d5563d73daf1326bbae9655f53f3fe4c7a0aab35",
    (24, 2, 1): "ce9a61a46e9763e35e726d13f6c9a68d79b38c7f1d0b126a45a841ad2bb37ea0",
    (24, 2, 2): "0d3b434b9f34a0708980ec03d28f8114f7b06b59662851e8fae07f391364f3fd",
    (24, 2, 4): "1de174c057513ab07151ee076b2ae78213ad0be1a047b9bf26284ec9d8737bb6",
    (24, 2, 5): "9b58d23663610525230efddf501a6bd118a8c4658ea8ee326a91fc0253d08ec0",
    (24, 2, 6): "42a374c1ad69c2004383807a7404a2fd4b68b58b74f7fc0f3ba8b734fa915c08",
    (24, 5, 1): "35bedb637fbd4c80371771d41664cd4f8fed7acff193ff1818a5a3f15224557e",
    (24, 5, 2): "8eca6831789f8f2c6ee8c091b8b078ba68a8ea51992bcacc7dd666af064ed770",
    (24, 5, 4): "1c76dbbc5780c86e75bbbbdcb2ce292a61801bfd915742899866646a121eb339",
    (24, 5, 5): "0f98ebbcad4cd7152686d4e5348e33877711a455a51c380eda11ae6ee3853fa1",
    (24, 5, 6): "4f229ef7f6ccc80a8758ccbf8babcecb07928a6ce3c083be63fb5204e93aac1f",
    (24, 7, 1): "45adcc8b45f3c2289392cfcfecf94c17631dd6a78dc52853e41df25ec00a8813",
    (24, 7, 2): "a58ddb596b562dbd94e58a6639ab69ccf80e115a439a2a9b79fed48816d4e9e8",
    (24, 7, 4): "df87ee8852ee2a8aab0f42ca26374a1456acd2c9fa2f06cb0c05fce6b69a570d",
    (24, 7, 5): "e2c67ca471211d75cd5578a0953fa68719b0e730e116706360dd89b0e1ceb1b1",
    (24, 7, 6): "b44b96dc677dd894370ccb17762d6b156f4524c2724659d6b92fd1ced3bfea33",
    (24, 0, 1): "27f913b2c4b4e0c7add8743b0009263803e618838d7747cecbd8eb17ec97017c",
    (24, 0, 2): "31263b8164639565b1194596001e2e8d7188c97ac079dda96cb61d95b4989dd0",
    (24, 0, 4): "ef48ae722fbbef2dc98421cf32a978439da5c2ac404564409a13fc38f983f37f",
    (24, 0, 5): "718c4c18dd935317b5b612f57c052b9ab371e1cfb5073fcaa91a5a319af94b66",
    (24, 0, 6): "8efd4b3da6134f377a8d6831f7d23e7a9620eda85a99d66a4e45f46e3d275cfe",
}


def longlive(a):
    import torch
    from . import attention, engine
    from .video import frames_for_blocks
    ks = a.k or [-1, 2, 5, 7, 0]
    e = engine.load("longlive", a.weights, attention=a.attention)
    env = attention.describe()
    is_reference = env["attention"] == "fa3" and env["compute_capability"].startswith("9.")
    print(f"{env['gpu']} (compute capability {env['compute_capability']}), attention {env['attention']}, torch {env['versions']['torch']}", flush=True)
    e.generate(LONGLIVE_PROMPTS[1], k=2, blocks=2, seed=SEED, decode=False)      # warm-up
    rows, failed = [], 0
    for blocks in LONGLIVE_BLOCKS:
        for k in ks:
            schedule = dict(anchors=[]) if k == 0 else dict(k=blocks if k == -1 else k)   # 0: every block drafted; -1: every block on the target
            for i, prompt in LONGLIVE_PROMPTS.items():
                v = e.generate(prompt, blocks=blocks, seed=SEED, decode=False, **schedule)
                latents, block_s = v.latents, v.block_seconds
                h = v.latent_sha256()
                ref = LONGLIVE_REFERENCE.get((blocks, k, i)) if is_reference else None
                status = "n/a" if ref is None else ("MATCH" if h == ref else "MISMATCH")
                failed += status == "MISMATCH"
                frames, diffusion = frames_for_blocks("longlive", blocks), sum(block_s)
                label = {-1: "target-only", 0: "drafter-only"}.get(k, f"k={k}")
                rows.append({"blocks": blocks, "k": k, "prompt": i, "diffusion_seconds": round(diffusion, 2), "fps": round(frames / diffusion, 2),
                             "sha256": h, "bitwise": status})
                print(f"{blocks} blocks {label:12s} prompt {i}: {diffusion:6.1f} s = {frames / diffusion:5.1f} fps  latents {status if is_reference else h[:12]}", flush=True)
                del latents, v
                torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"environment": env, "settings": {"backbone": "longlive", "blocks": LONGLIVE_BLOCKS, "seed": SEED, "k": ks, "kv_mode": "shared"},
                       "results": rows}, f, indent=1)
    if not is_reference or not LONGLIVE_REFERENCE:
        print("bitwise check: not applicable" + ("" if is_reference else " (the reference latents are for Hopper + FlashAttention 3)"))
        return 0
    print("bitwise check:", "FAILED" if failed else "all match")
    return 1 if failed else 0


def helios(a):
    import os
    import imageio.v2 as imageio
    import torch
    from . import engine
    ks = a.k or [7]
    e = engine.load("helios", a.weights, prompts=list(HELIOS_PROMPTS.values()))
    rows, failed = [], 0
    for k in ks:
        for i, prompt in HELIOS_PROMPTS.items():
            v = e.generate(prompt, k=k, blocks=HELIOS_CHUNKS, seed=HELIOS_SEED0 + i)
            latents, frames, secs = v.latents, v.frames, v.seconds
            h = v.latent_sha256()
            ref = HELIOS_REFERENCE.get((k, i))
            status = "n/a" if ref is None else ("MATCH" if h == ref else "MISMATCH")
            failed += status == "MISMATCH"
            fh = hashlib.sha256(frames.tobytes()).hexdigest()
            rows.append({"k": k, "prompt": i, "seconds": round(secs, 2), "sha256": h, "frames_sha256": fh, "bitwise": status})
            print(f"k={k} prompt {i}: {secs:6.1f} s  latents {status}", flush=True)
            if a.save_mp4:
                os.makedirs(os.path.join(a.save_mp4, f"k{k}"), exist_ok=True)
                imageio.mimwrite(os.path.join(a.save_mp4, f"k{k}", f"prompt_{i:03d}.mp4"), list(frames), fps=16, quality=7)
            del latents, frames, v
            torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    print("bitwise check:", "FAILED" if failed else "all match")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
