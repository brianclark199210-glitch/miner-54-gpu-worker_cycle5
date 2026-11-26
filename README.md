# GPU worker for subnet 54, Phase 5 Cycle 2

The miner axon is the process that talks to validators. The GPU worker only turns files into new files: face images, one screen-replay image, and voice clips. It downloads each input from the file API, processes it, and uploads the result to that same API so the miner on the VPS can pick it up. Redis stores the job id, not the bytes.

A round is eleven files:

| File | Count | Score share | Redis list |
| --- | ---: | ---: | --- |
| Face image | 5 | 50% | `gw:q:face` |
| Screen-replay image | 1 | 25% | `gw:q:screen` |
| Voice clip | 5 | 25% | `gw:q:voice` |

The worker pops face images, then the screen image, then voice. One GPU runs one file at a time.

## Flow

1. The miner uploads the seed image and the reference WAV: `POST /v1/files`.
2. The miner enqueues one image or voice job per output. The job stores the file id and the prompt.
3. The worker downloads that file, runs CUDA, and uploads the processed file back to the file API.
4. The miner collects those image and voice files with `WorkerClient.collect` and submits them itself.

Face variations are `background_in`, `background_out`, `lighting_edit+expression_edit`, `lighting_edit+pose_edit`, and `pose_edit+expression_edit`, each at `light`, `medium`, or `far`.

Voice variations are `neutral`, `surprised`, `excited`, `angry`, and `whisper`. Each clip also has a noise level: `none`, `light`, or `high`. The worker applies that noise after the clone command when `GW_VOICE_APPLY_NOISE=1`.

Screen replay names a device (`phone`, `tablet`, `laptop`, `monitor`, `tv`) and at least two cues: `moire_pixel_grid`, `screen_glare_hotspots`, `perspective_keystone_distortion`, `gamma_contrast_shift`, `edge_crop_cues`.

## Run on the CUDA VPS

Redis and the file API:

```bash
cp .env.example .env
# set FILE_API_TOKEN, HF_TOKEN, and GW_VOICE_COMMAND
docker compose up -d
```

The worker uses the miner virtualenv so it can see PyTorch and FLUX:

```bash
set -a && source .env && set +a
/root/bittensor/vegabond/MIID-subnet/miner_env/bin/python -m pip install -r requirements.txt
/root/bittensor/vegabond/MIID-subnet/miner_env/bin/python -m gpu_worker check
/root/bittensor/vegabond/MIID-subnet/miner_env/bin/python -m gpu_worker worker
```

With `GW_IMAGE_ENGINE=miid` and `FLUX_DEVICE=cuda`, the worker starts only when PyTorch can see a CUDA device. `GW_IMAGE_ENGINE=stub` only exercises the queue. Stub results are tagged `engine=stub`, and the client will not hand those bytes back for an S3 submission.

Voice is a command you supply, for example a CosyVoice or XTTS script. The placeholders are `{ref}`, `{out}`, `{text_file}`, `{variation_type}`, `{noise}`, and `{language}`. The spoken text is written to `{text_file}`. If the command already mixes background noise, set `GW_VOICE_APPLY_NOISE=0`.

```bash
python -m gpu_worker enqueue --challenge demo --image seed.png --voice ref.wav --text "three orange book"
python -m gpu_worker wait --challenge demo --timeout 100
```

A unit file is in `deploy/gpu-worker.service`.

## Miner side

From the miner process, after the validator synapse arrives:

```python
from gpu_worker.client import WorkerClient
from gpu_worker.config import Settings
from gpu_worker.queue import connect

settings = Settings.from_env()
client = WorkerClient(connect(settings.redis_url), settings)
screen = next(
    item for item in image_request.variation_requests
    if item.type == "screen_replay"
)
job_ids = client.submit_round(
    challenge_id=image_request.challenge_id,
    image=base_image_bytes,
    face_requests=[
        {
            "variation_type": item.type,
            "intensity": item.intensity,
            "description": item.description,
            "detail": item.detail,
        }
        for item in image_request.variation_requests
        if item.type != "screen_replay"
    ],
    screen_request={
        "description": screen.description,
        "detail": screen.detail,
    },
    wav=reference_wav_bytes,
    voice_requests=[
        {
            "variation_type": item.type,
            "noise": item.noise,
            "language": voice_request.language,
            "target_text": voice_request.target_text,
            "detail": item.detail,
        }
        for item in voice_request.variation_requests
    ],
)
finished = client.collect(job_ids, timeout=100)
# finished["images"] are PNG bytes. finished["voices"] are WAV bytes.
# The miner submits those files. This package stops at the file handoff.
```

`collect` downloads the files the worker uploaded. `fetch` refuses `engine=stub`.

## Tests

```bash
python -m unittest tests.test_flow
```
