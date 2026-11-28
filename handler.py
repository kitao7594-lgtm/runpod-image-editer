"""RunPod Serverless worker: Qwen-Image-Edit (instruction-based image editing).

- 日本語・英語・中国語の「指示文」で画像を編集するモデルです（タグ式プロンプトではありません）。
- フィルタリングは行いません。成人向けの利用は、18歳以上・被写体の同意がある素材のみを
  対象としてください。未成年を想起させる内容は絶対に扱わないでください。

Accepts the app job payload:
  input: {
    image: base64 string (source image),
    reference_images: optional list of base64 strings (max 2 extra images
                      passed to the model together with the source),
    prompt: edit instruction (Japanese / English / Chinese OK),
    negative_prompt: optional,
    steps: optional int (clamped 1-50, default 40),
    true_cfg_scale: optional float (default 4.0; use 1.0 with Lightning LoRA),
    seed: optional int (>=0 for reproducible results),
    lora_id: optional HF repo id of a LoRA (e.g. "user/my-lora"),
    lora_file: optional weight file name inside the LoRA repo,
    lora_scale: optional float (default 1.0, clamped 0.0-2.0),
    loras: optional list (max 4) of {"id", "file", "scale"} entries that
           supersedes the lora_* fields when present. "id" may be an HF
           repo id, a civarchive.com / civitai.com model page URL (with
           or without ?modelVersionId=), a bare Civitai version ID, or a
           direct .safetensors URL. Civitai downloads use the endpoint
           environment variable CIVITAI_API_TOKEN and are cached under
           LORA_CACHE_DIR (default /tmp/loras) for the worker's life.
    ... (mode / nsfw / strength / guidance_scale are accepted and ignored)
  }
Returns {"image": base64 PNG} or {"error": "..."}.
"""

import base64
import io
import json
import os
import re
import traceback
import urllib.error
import urllib.parse
import urllib.request

import torch
from PIL import Image

import runpod

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen-Image-Edit-2511")
DEFAULT_STEPS = 40
DEFAULT_TRUE_CFG_SCALE = 4.0

_pipe = None
_adapters = {}                  # lora spec key -> adapter name (loaded)
_lora_state = {"applied": None, "seq": 0}  # (names, scales) last set

LORA_CACHE_DIR = os.environ.get("LORA_CACHE_DIR", "/tmp/loras")

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


def _vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    return props.total_memory / (1024 ** 3)


def load_pipe():
    global _pipe
    if _pipe is not None:
        return _pipe
    print(f"[load] loading {MODEL_ID} ...", flush=True)
    # Import here (not at module top level) so that an import failure is
    # reported as a job error instead of crash-looping the whole worker.
    from diffusers import QwenImageEditPlusPipeline

    pipe = QwenImageEditPlusPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16
    )
    vram = _vram_gb()
    print(f"[load] GPU VRAM: {vram:.1f} GB", flush=True)
    if vram >= 55:
        pipe.to("cuda")
        print("[load] mode: full GPU (bf16)", flush=True)
    else:
        # Smaller GPUs: offload components to CPU RAM (slower, but works).
        pipe.enable_model_cpu_offload()
        print("[load] mode: model CPU offload", flush=True)
    pipe.set_progress_bar_config(disable=True)
    _pipe = pipe
    print("[load] pipeline ready", flush=True)
    return _pipe


def _fetch_to_file(url, dest, headers):
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return tmp


def _download(url, dest, min_bytes, token=""):
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    # Civitai sits behind Cloudflare, which rejects the default
    # Python-urllib user agent with 403, so always send a browser UA.
    # For the token, try the Authorization header first and fall back
    # to the ?token= query parameter Civitai also accepts.
    attempts = []
    if token:
        attempts.append((url, {"User-Agent": _UA, "Authorization": f"Bearer {token}"}))
        sep = "&" if "?" in url else "?"
        attempts.append((f"{url}{sep}token={token}", {"User-Agent": _UA}))
    else:
        attempts.append((url, {"User-Agent": _UA}))

    last_error = None
    for attempt_url, headers in attempts:
        try:
            tmp = _fetch_to_file(attempt_url, dest, headers)
            size = os.path.getsize(tmp)
            if size < min_bytes:
                os.remove(tmp)
                raise RuntimeError(
                    f"Download too small ({size} bytes) for {os.path.basename(dest)}"
                )
            os.rename(tmp, dest)
            print(f"[lora] downloaded {dest} ({size} bytes)", flush=True)
            return
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            last_error = f"HTTP {exc.code} for {os.path.basename(dest)}: {body}"
            print(f"[lora] download attempt failed: {last_error}", flush=True)
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            print(f"[lora] download attempt failed: {last_error}", flush=True)
    raise RuntimeError(
        f"All download attempts failed for {os.path.basename(dest)}. "
        f"Last error: {last_error}. "
        "For Civitai LoRAs, check the CIVITAI_API_TOKEN endpoint env var."
    )


def _civitai_latest_version_id(model_id, token):
    headers = {"User-Agent": _UA}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        f"https://civitai.com/api/v1/models/{model_id}", headers=headers
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Civitai model {model_id} was not found (HTTP {exc.code}); "
            "it may have been deleted from Civitai"
        ) from exc
    versions = data.get("modelVersions") or []
    if not versions:
        raise RuntimeError(f"Civitai model {model_id} has no downloadable versions")
    return int(versions[0]["id"])


def _download_lora_ref(ref, token):
    """If ref points to Civitai/civarchive or a direct file URL, download
    it and return the local path. HF repo ids return None.

    civarchive.com reuses Civitai's model/version IDs, so a civarchive
    page URL resolves to a Civitai download with the endpoint token.
    """
    # civarchive also lists platform mirrors (SeaArt, CivitasBay, ...)
    # whose IDs are not Civitai IDs; those files cannot be fetched
    # through Civitai. Fail loudly instead of guessing an ID.
    m = re.search(r"civarchive\.com/([a-z]+)/models/", ref)
    if m is not None:
        raise ValueError(
            f"This civarchive URL is the {m.group(1)} platform version, "
            "which has no Civitai ID and cannot be downloaded automatically. "
            "Use the model's civitai.com page URL (or its "
            "civarchive.com/models/<numeric id> page) instead."
        )
    if ref.startswith("civitai-version:") or ref.startswith("civitai-model:"):
        kind, _, value = ref.partition(":")
        if kind == "civitai-model":
            try:
                value = str(_civitai_latest_version_id(value, token))
            except Exception:
                pass  # the value may be a version ID; try it directly
        dest = os.path.join(LORA_CACHE_DIR, f"civitai_{value}.safetensors")
        _download(
            f"https://civitai.com/api/download/models/{value}",
            dest,
            1_000_000,
            token=token,
        )
        return dest
    version_id = None
    m = re.search(r"modelVersionId=(\d+)", ref) or re.search(
        r"civitai\.com/api/download/models/(\d+)", ref
    )
    if m is not None:
        version_id = m.group(1)
    elif ref.isdigit():
        version_id = ref
    else:
        m = re.search(r"/models/(\d+)(?:[/?#]|$)", ref)
        if m is not None and ("civitai" in ref or "civarchive" in ref):
            version_id = str(_civitai_latest_version_id(m.group(1), token))
    if version_id is not None:
        dest = os.path.join(LORA_CACHE_DIR, f"civitai_{version_id}.safetensors")
        _download(
            f"https://civitai.com/api/download/models/{version_id}",
            dest,
            1_000_000,
            token=token,
        )
        return dest
    if ref.startswith("http"):
        filename = os.path.basename(urllib.parse.urlparse(ref).path)
        if not filename.endswith(".safetensors"):
            raise ValueError(
                f"Direct LoRA URL must point to a .safetensors file: {ref}"
            )
        filename = re.sub(r"[^A-Za-z0-9._-]", "_", filename)
        dest = os.path.join(LORA_CACHE_DIR, filename)
        _download(ref, dest, 1_000_000, token=token if "civitai" in ref else "")
        return dest
    return None


def _parse_lora_specs(inp):
    """Normalize the payload into [(spec_key, scale), ...] where
    spec_key is ("hf", repo_id, file) or ("file", local_path)."""
    raw = inp.get("loras")
    items = []
    if isinstance(raw, list) and raw:
        for entry in raw[:4]:
            if isinstance(entry, str):
                entry = {"id": entry}
            if not isinstance(entry, dict):
                continue
            ref = str(
                entry.get("id") or entry.get("url") or entry.get("lora_id") or ""
            ).strip()
            version = entry.get("civitai_version_id") or entry.get("version_id")
            model = entry.get("civitai_model_id")
            if version:
                ref = f"civitai-version:{version}"
            elif model and not ref:
                ref = f"civitai-model:{model}"
            if not ref:
                continue
            scale = _float_or(entry.get("scale", entry.get("lora_scale")), 1.0)
            items.append(
                {
                    "ref": ref,
                    "file": str(
                        entry.get("file") or entry.get("lora_file") or ""
                    ).strip(),
                    "scale": max(0.0, min(2.0, scale)),
                }
            )
    # The legacy lora_* fields (used by the app's Lightning preset) are
    # appended after any `loras` entries, so a preset and user LoRAs can
    # be combined; the preset then applies last.
    legacy_ref = (inp.get("lora_id") or "").strip()
    if legacy_ref:
        legacy_file = (inp.get("lora_file") or "").strip()
        if not any(
            it["ref"] == legacy_ref and it["file"] == legacy_file for it in items
        ):
            scale = _float_or(inp.get("lora_scale"), 1.0)
            items.append(
                {
                    "ref": legacy_ref,
                    "file": legacy_file,
                    "scale": max(0.0, min(2.0, scale)),
                }
            )
    items = items[:4]
    token = os.environ.get("CIVITAI_API_TOKEN", "")
    specs = []
    for item in items:
        local = _download_lora_ref(item["ref"], token)
        if local:
            specs.append((("file", local), item["scale"]))
        else:
            specs.append((("hf", item["ref"], item["file"]), item["scale"]))
    return specs


def ensure_loras(pipe, specs):
    """Load / unload / rescale the LoRA adapter set to match the job."""
    desired = [key for key, _ in specs]
    stale = [name for key, name in _adapters.items() if key not in desired]
    if stale:
        try:
            pipe.delete_adapters(stale)
            for key in [k for k, n in _adapters.items() if n in stale]:
                del _adapters[key]
        except Exception:
            pipe.unload_lora_weights()
            _adapters.clear()
        _lora_state["applied"] = None
        print(f"[lora] unloaded {stale}", flush=True)
    for key, _scale in specs:
        if key in _adapters:
            continue
        name = f"lora_{_lora_state['seq']}"
        _lora_state["seq"] += 1
        if key[0] == "hf":
            kwargs = {"adapter_name": name}
            if key[2]:
                kwargs["weight_name"] = key[2]
            pipe.load_lora_weights(key[1], **kwargs)
        else:
            pipe.load_lora_weights(key[1], adapter_name=name)
        _adapters[key] = name
        print(f"[lora] loaded {key} as {name}", flush=True)
    if specs:
        names = [_adapters[key] for key, _ in specs]
        scales = [scale for _, scale in specs]
        if _lora_state["applied"] != (tuple(names), tuple(scales)):
            pipe.set_adapters(names, adapter_weights=scales)
            _lora_state["applied"] = (tuple(names), tuple(scales))
            print(f"[lora] active: {list(zip(names, scales))}", flush=True)
    elif _lora_state["applied"] is not None:
        pipe.unload_lora_weights()
        _adapters.clear()
        _lora_state["applied"] = None
        print("[lora] all unloaded", flush=True)


def _decode_image(data: str) -> Image.Image:
    if isinstance(data, str) and data.startswith("data:"):
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _encode_image(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _float_or(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def handler(job):
    try:
        inp = job.get("input") or {}
        image_b64 = inp.get("image")
        if not image_b64:
            return {"error": "input.image is required"}
        prompt = (inp.get("prompt") or "").strip()
        if not prompt:
            return {"error": "input.prompt is required"}
        negative_prompt = inp.get("negative_prompt") or " "

        try:
            steps = int(inp.get("steps") or DEFAULT_STEPS)
        except (TypeError, ValueError):
            steps = DEFAULT_STEPS
        steps = max(1, min(steps, 50))

        true_cfg_scale = _float_or(inp.get("true_cfg_scale"),
                                   DEFAULT_TRUE_CFG_SCALE)
        true_cfg_scale = max(1.0, min(true_cfg_scale, 10.0))

        generator = None
        seed = inp.get("seed")
        if seed is not None:
            try:
                seed_val = int(seed)
                if seed_val >= 0:
                    generator = torch.Generator(device="cuda").manual_seed(seed_val)
            except (TypeError, ValueError):
                generator = None

        pipe = load_pipe()

        # LoRAs: download any Civitai/URL refs, then match the loaded
        # adapter set to this job's request.
        try:
            specs = _parse_lora_specs(inp)
            ensure_loras(pipe, specs)
        except Exception:
            # Never leave a half-loaded adapter behind.
            try:
                pipe.unload_lora_weights()
            except Exception:
                pass
            _adapters.clear()
            _lora_state["applied"] = None
            raise

        # Images: source first, then up to 2 reference images.
        images = [_decode_image(image_b64)]
        refs = inp.get("reference_images") or []
        if isinstance(refs, list):
            for ref_b64 in refs[:2]:
                if ref_b64:
                    images.append(_decode_image(ref_b64))
        if len(images) > 1:
            print(f"[job] {len(images)} input images (incl. references)",
                  flush=True)

        with torch.inference_mode():
            output = pipe(
                image=images,
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=steps,
                true_cfg_scale=true_cfg_scale,
                guidance_scale=1.0,
                generator=generator,
            )
        return {"image": _encode_image(output.images[0])}
    except Exception as exc:  # never crash the worker; report via job result
        traceback.print_exc()
        return {"error": f"{type(exc).__name__}: {exc}"}


# Warmup: preload the model, but never crash the worker if it fails.
# The first real job will retry the load and surface the error instead.
try:
    load_pipe()
except Exception:
    traceback.print_exc()
    print("[warmup] model preload failed (will retry on first job)", flush=True)

runpod.serverless.start({"handler": handler})
