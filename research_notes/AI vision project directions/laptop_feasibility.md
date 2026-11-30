# Laptop Feasibility: CV / ML / RL Projects on a MacBook Air M3 (16GB, fanless, Apple Silicon)

Research date: 2026-11-30. About 17 searches and fetches. Most performance numbers come from community or vendor pages, not controlled benchmarks. Items with no source are marked as inference or gap.

## Which simulators actually install and run on Apple Silicon in 2025-2026?

### Takeaway
The lightweight Python simulators are the safe choices: MuJoCo (CPU), highway-env, ViZDoom wheels, MetaDrive with caveats, and PyBullet through an arm64 fork. CARLA runs only through a Wine/D3DMetal workaround, and only on some versions. Gazebo has official arm64 Homebrew bottles for Jetty, but only on Sequoia. Isaac Lab has no official macOS support. For a fanless 16GB Air, the heavy 3D sims (CARLA, Isaac, Habitat) are poor bets. Use them through Colab or a remote Linux machine, or skip them.

### Cited Findings
**CARLA**
- CARLA is designed for Windows and Linux with Nvidia GPUs and has no native macOS support. — [nveshaan blog, Jul 2025](https://nveshaan.github.io/blog/macarla/)
- The community workaround runs the Windows CARLA release under Wine with Winery/Sikarugir: install vcrun2019/2022 through Winetricks and pick the D3DMetal renderer. It is not a native or source build. — [nveshaan blog](https://nveshaan.github.io/blog/macarla/)
- Results from that workaround:
  - M1 Pro 16GB: v0.9.11 to v0.9.14 ran, but v0.9.15+ failed to render.
  - Mac Mini M4 24GB: v0.9.11 to v0.9.15 ran at 30-60 FPS, and v0.10.0 ran at 10-15 FPS.
  - The author says v0.9.15+ and v0.10.0 need 24GB of RAM, and that M1/M2 chips may be too slow.
  - The author also says the guide is outdated as of 2026. — [nveshaan blog](https://nveshaan.github.io/blog/macarla/)
- An older GitHub PR #5086, "Add early support for Apple Silicon (M1) build", proposed source-build patches. I did not verify whether it was merged. — [GitHub PR #5086](https://www.github.com/carla-simulator/carla/pull/5086)
- An older course guide says the official CARLA binaries do not support macOS. This may be outdated. — [Installing_CARLA.md](https://github.com/munirjojoverge/Self-Driving-Vehicle-Control-Using-Carla/blob/master/Installing_CARLA.md)

**MetaDrive**
- MetaDrive installs with a pip/editable install. The docs list two known issues: "Mac with M1 chip is incompatible with Panda3D rendering utilities", and Pygame 1.9.6 shows a blank window on M1, which upgrading to pygame>=2.0.0 fixes. CUDA offscreen rendering is Linux/Windows only. — [MetaDrive install docs](https://metadrive-simulator.readthedocs.io/en/latest/install.html)

**highway-env**
- The official install is a plain `pip install highway-env`. The docs have special-case notes only for Ubuntu and say nothing about macOS problems. — [highway-env installation](https://highway-env.farama.org/installation)

**Isaac Lab / Isaac Sim**
- Isaac Lab is built on Isaac Sim, which uses RTX rendering and PhysX. — [Isaac Lab paper, arXiv 2511.04831](https://arxiv.org/html/2511.04831v1)
- An NVIDIA forum post says Omniverse is officially supported only on Windows and Linux with an NVIDIA RTX GPU. — [NVIDIA forum](https://forums.developer.nvidia.com/t/support-for-macos-x86-64-intel-chip-for-kit-app-template-repo/365384)
- A community fork, "IsaacLab-mlx" (RobotFlow-Labs), swaps CUDA parts for MLX and Metal. It does not claim full Isaac Sim compatibility and leaves out RTX sensors, camera pipelines and Warp kernels. — [IsaacLab-mlx](https://ithub.global.ssl.fastly.net/RobotFlow-Labs/IsaacLab-mlx)

**MuJoCo / MJX**
- The MuJoCo docs say MJX runs on every platform JAX supports, including Apple Silicon. — [MuJoCo MJX docs](https://mujoco.org/book/mjx.html)
- Apple says the jax-metal plug-in is experimental and not all JAX functionality may be supported. — [Apple: Accelerated JAX on Mac](https://developer.apple.com/metal/jax/)
- A 2024 Apple forum thread calls jax-metal "for all effects and purposes, broken". It is older, so the status may have changed. — [Apple dev forum](https://developer.apple.com/forums/thread/743350)
- An unofficial playbook claims MJX on Metal reaches 650k steps/s on an M3 Max. This is unverified. — [svah-x mac-playbooks](https://svah-x.github.io/mac-playbooks/playbooks/mujoco)

**PyBullet**
- `pybullet-arm64` is a maintained fork with a macOS arm64 build fix. It is a drop-in replacement with wheels for macOS 14+ arm64. This suggests upstream pybullet has had arm64 build trouble. — [PyPI pybullet-arm64](https://pypi.org/project/pybullet-arm64/)

**ViZDoom**
- The official docs say both Intel and Apple Silicon are supported, with prebuilt wheels for Apple Silicon on macOS 14.0+. Python 3.13 needs the 1.3.0.dev release, and NumPy 2 needs ViZDoom 1.2.4+. — [PyPI vizdoom](https://pypi.org/project/vizdoom); [ViZDoom quickstart](https://vizdoom.farama.org/introduction/python_quickstart/)
- Older README guidance says it builds from source on M1/M2, with Homebrew cmake/boost/sdl2/openal-soft as prerequisites. — [ViZDoom GitHub](https://www.github.com/mwydmuch/ViZDoom)

**Gazebo**
- Prebuilt Gazebo Jetty bottles exist for macOS Sequoia on Apple Silicon through the `osrf/simulation` Homebrew tap. Other macOS versions build from source, which is slow. — [Gazebo macOS install](https://gazebosim.org/docs/latest/install_osx)
- The Gazebo PMC will drop Harmonic and Fortress support on macOS on 2027-01-10. — [Open Robotics discourse](https://discourse.openrobotics.org/t/early-end-of-support-of-gazebo-harmonic-fortress-on-macos/59605)
- A third-party repo reports a Protobuf ABI mismatch (Jetty expects 32.0, Homebrew ships 33.1) that breaks builds. This is unverified. — [gz-macOS](https://gh.r-mj.com/idesign0/gz-macOS)

**Webots**
- Webots is listed as available for macOS, Windows and Ubuntu. Arm64 is not stated explicitly. — [CMU course page](https://courses.ideate.cmu.edu/16-375/f2025/text/simulations/installation.html)

**Habitat-sim**
- A fork README says the headless EGL mode does not work on macOS. I found no official Apple Silicon statement. — [habitat-sim fork](https://github.com/New-Cool-Discoveries/habitat-sim)

**AirSim / Colosseum**
- AirSim has a macOS build doc for v1.8.0. AirSim itself was archived by Microsoft. — [AirSim build_macos](https://github.com/microsoft/AirSim/blob/v1.8.0-windows/docs/build_macos.md)
- Unreal Engine 5.2+ has native Apple Silicon support. — [Unreal Engine blog](https://www.unrealengine.com/tech-blog/unreal-engine-5-2-brings-native-support-for-apple-silicon-and-other-developments-for-macos)

### Inferences
- **Tier A (pip install, low risk):** highway-env, MuJoCo (CPU, via the official `mujoco` wheels), ViZDoom, Gymnasium classic and Box2D. These are good for RL demos with rendered rollouts.
- **Tier B (works with friction):** MetaDrive (rendering caveats), PyBullet (use the arm64 fork), Webots (desktop app), and Gazebo Jetty (Sequoia only).
- **Tier C (avoid on an Air):** CARLA (Wine hack, about 16GB RAM ceiling, outdated guide), Isaac Lab (NVIDIA-only), Habitat (no EGL on Mac), and AirSim/Colosseum (Unreal source builds are heavy).
- A fanless Air running a 3D simulator and model inference at the same time will throttle (see the gotchas section). Record sim rollouts offline, then run perception on the recordings.

### Gaps
- There was no official 2026 statement from CARLA on macOS. I did not check whether PR #5086 was merged.
- I could not confirm whether Colosseum (the AirSim successor) builds on Apple Silicon.
- Official Habitat-sim conda builds for osx-arm64 were not checked. Webots arm64 native vs Rosetta was not confirmed.
- I found no M3 Air throughput numbers for MetaDrive or highway-env.

## Which datasets are small enough to train/fine-tune on an M3 Air?

### Takeaway
nuScenes-mini (~4GB), IDD-Lite (<50MB), the IDD segmentation set (~10k images), VisDrone (~2GB, 8.6k images) and MVTec AD/VisA-scale anomaly sets are realistic to fine-tune on 16GB. Use small YOLO models or anomaly methods (PatchCore-style), and expect hours, not minutes. SKU-110K (~13.6GB, very dense boxes) and the full BDD100K or nuScenes are better subsampled or trained on Colab.

### Cited Findings
- **nuScenes v1.0-mini:** 10 scenes, 404 samples, about 4.17GB. The full release is about 400GB. — [arXiv 2409.11969](https://arxiv.org/pdf/2409.11969); [nuScenes practical guide](https://kvynlim.github.io/industry-research/30-autonomy-stack/perception/datasets-benchmarks/nuscenes-waymo-practical-guide)
- **IDD (India Driving Dataset, IIIT Hyderabad):**
  - Original release: 10,004 finely annotated images, 34 classes, 182 drive sequences from Hyderabad and Bengaluru, mostly 1080p. — [IDD paper arXiv 1811.10200](https://arxiv.org/pdf/1811.10200)
  - Larger release: about 20k images (14k/2k/4k) plus stereo, GPS, 16-ch LiDAR and OBD data. — [IIIT INAI IDD page](https://inai.iiit.ac.in/domains/idd.html)
  - IDD-Lite: under 50MB, 7 classes, built for resource-constrained training. — [IDD challenge 2019](https://cvit.iiit.ac.in/ncvpripg19/idd-challenge)
  - Registration is required at idd.insaan.iiit.ac.in. — [IDD challenge 2019](https://cvit.iiit.ac.in/ncvpripg19/idd-challenge)
  - IDD-3D exists for 3D unstructured road scenes. — [arXiv 2210.12878](https://arxiv.org/pdf/2210.12878)
  - A later paper cites an IDD detection set with 46,588 images. — [arXiv 2507.19912](https://arxiv.org/pdf/2507.19912v1)
- **VisDrone (Ultralytics config):** 8,629 images (6,471 train / 548 val / 1,610 test-dev). It downloads as about 2GB and needs about 4GB free during extraction. Ultralytics downloads it automatically on first train. — [Ultralytics VisDrone docs](https://docs.ultralytics.com/datasets/detect/visdrone)
- **SKU-110K:** more than 11k images and 1.7M boxes. A third-party copy of the Ultralytics YAML lists a 13.6GB download and 8,219 train images. This is unverified. — [Ultralytics datasets overview](https://docs.ultralytics.com/datasets); [HF YAML copy](https://huggingface.co/akswelh/Test_model1/blob/main/ultralytics/cfg/datasets/SKU-110K.yaml)

### Inferences
- The best India-specific, industry-relevant option is IDD. IDD-Lite gives a fast segmentation prototype, and the IDD detection subset supports Indian-traffic object detection (auto-rickshaws and similar classes, from domain knowledge).
- Ultralytics-native datasets (VisDrone, SKU-110K) cut pipeline friction because the YAML configs handle download and conversion.
- Fine-tuning is feasible on M3: YOLO11n/s at imgsz 640 with small batches on MPS. Full training on SKU-110K or BDD100K belongs on Colab.

### Gaps
- No sources were gathered for exact sizes of BDD100K, MOT17/20, SportsMOT, SoccerNet, MVTec AD, VisA or PlantVillage. From memory, and unverified: MVTec AD is about 5GB with 15 categories, PlantVillage is about 54k leaf images, and MOT17 is a few GB. Verify these before citing.
- I found no measured M3 training times for any dataset.

## What FPS do common detection/tracking/segmentation models get on M-series chips?

### Takeaway
On a MacBook Air M3 16GB, YOLO11n runs at about 9ms of inference on PyTorch MPS. Through CoreML (via ONNX in an Elixir pipeline) it reaches about 50 FPS end to end. YOLO11m runs at about 22-25 FPS. Depth Anything V2 Small runs at about 25-33ms per frame on M-series via CoreML (about 30 FPS). SAM2-tiny is not clearly real-time on Macs, at about 10-14 FPS per image on an M2 Max. Small VLMs via MLX are interactive (seconds per answer), not per-frame real-time.

### Cited Findings
- **MacBook Air M3, 8-core, 16GB, Ultralytics Python:**
  - yolo11n on CPU: 25.8ms inference.
  - yolo11n on MPS: 9.2ms inference, plus 1.4ms preprocess and 5.3ms postprocess. My arithmetic puts this at about 63 FPS of pipeline compute.
  - yolo11m on MPS: 23.3ms inference plus 11.8ms postprocess, about 28 FPS. — [Elixir YOLO benchmarks on MacBook Air M3](https://yolo.hexdocs.pm/macbook_air_m3.html)
- **Same machine, ONNX with the CoreML execution provider:** yolo11n runs in 15.6ms, about 20ms frame to detections, about 50 FPS. yolo11m runs in 39.7ms, about 22 FPS. The page does not mention thermals or a date. — [same source](https://yolo.hexdocs.pm/macbook_air_m3.html)
- **Hugging Face CoreML YOLO11 metadata:** yolo11m FP32 about 59.5 FPS, yolo11s INT8 about 99 FPS, yolo11x FP16 about 32 FPS. The hardware is unspecified. — [SharpAI yolo11m-coreml](https://huggingface.co/SharpAI/yolo11m-coreml/blob/main/metadata.json); [yolo11s int8](https://huggingface.co/SharpAI/yolo11s-coreml-int8/blob/main/metadata.json)
- Ultralytics has an official blog on exporting YOLO11 to CoreML for Apple devices. — [Ultralytics blog](https://www.ultralytics.com/ru/blog/bringing-ultralytics-yolo11-to-apple-devices-via-coreml)
- **Depth Anything V2 Small, Apple CoreML F16 (24.8M params, about 50MB):**
  - M3 Max: about 24.6ms on the Neural Engine.
  - M1 Max: about 33ms.
  - iPhone 15 Pro Max: about 34ms. — [Apple coreml-depth-anything-v2-small](https://huggingface.co/apple/coreml-depth-anything-v2-small); [Apple Core ML models](https://developer.apple.com/machine-learning/models/)
- **SAM 2.1 tiny:**
  - M2 Max at 1024x1024: 96.6ms on Torch/MPS and 71.3ms on MLX (about 10 and 14 FPS, single image). — [sam2.1-hiera-tiny-mlx](https://huggingface.co/avbiswas/sam2.1-hiera-tiny-mlx)
  - Apple publishes Core ML SAM 2.1 Tiny. — [apple/coreml-sam2.1-tiny](https://huggingface.co/apple/coreml-sam2.1-tiny)
  - The EdgeTAM paper says the smallest SAM2 runs at about 1 FPS on iPhone 15 Pro Max in CoreML, versus 16 FPS for EdgeTAM. — [EdgeTAM paper](https://huggingface.co/papers/2501.07256.md)
  - A 2026 blog measured about 1.5-1.6s per prompt update with Ultralytics SAM on Mac MPS. — [ice-ice-bear blog, Apr 2026](https://ice-ice-bear.github.io/posts/2026-04-08-sam2-mac)
- **Small VLMs via MLX:**
  - SmolVLM on an M2 64GB: about 75 tok/s generation. — [Simon Willison](https://simonwillison.net/2024/Nov/28/smolvlm)
  - Qwen2.5-VL-7B 4-bit is estimated at 10-20 tok/s on M2/M3. This is an estimate, not a measurement. — [mac-playbooks mlx-vlm](https://svah-x.github.io/mac-playbooks/playbooks/mlx-vlm)
  - A realtime SmolVLM webcam demo using MLX-VLM exists, tuned on an M1 MBP with 4-bit weights. — [mlx-vlm-smolvlm-realtime-webcam](https://github.forks.workers.dev/davepoon/mlx-vlm-smolvlm-realtime-webcam)
  - MLX-VLM supports video input for Qwen2.5-VL; SmolVLM2 targets video on-device. — [mlx-vlm GitHub](https://github.com/Blaizzy/mlx-vlm); [HF SmolVLM2 blog](https://huggingface.co/blog/smolvlm2)

### Inferences
- A realistic live pipeline on an M3 Air is YOLO11n/s plus a tracker (ByteTrack/BoT-SORT built into Ultralytics) at 30+ FPS for 640px webcam or video input. Adding Depth Anything Small through CoreML probably halves throughput, landing around 15-25 FPS combined. This is an estimate.
- Use SAM2 for prompted, offline or keyframe segmentation, or EdgeTAM-style models, rather than per-frame live use.
- A VLM fits as a "scene narrator" called every few seconds, not every frame.
- The ~16GB memory leaves room for a 4-bit 2-7B VLM plus a detector, but not much more.

### Gaps
- I found no sourced M3 FPS numbers for RT-DETR, MediaPipe (commonly cited as real-time on CPU, but not verified here), YOLOv8 specifically, or Depth Anything on a base M3 (only M3 Max and M1 Max).
- I found no sustained (10+ minute) FPS measurements on a fanless Air.

## Known gotchas (MPS op gaps, thermal throttling)?

### Takeaway
PyTorch MPS is still described as beta. Missing ops need `PYTORCH_ENABLE_MPS_FALLBACK=1`, and that path is slower. Users report YOLO training on MPS as slow, sometimes slower than CPU because of transfer overhead. The fanless M3 Air loses about 25-30% GPU performance under sustained load, and about 50% with the lid closed. Plan short training runs, CoreML/ANE inference, and Colab for heavy training.

### Cited Findings
- PyTorch's MPS backend is in beta. Unsupported ops can fall back to CPU with `PYTORCH_ENABLE_MPS_FALLBACK=1`, which is slower than native. — [PyTorch forum](https://discuss.pytorch.org/t/current-state-of-mps/172212); [HF Transformers Apple Silicon docs](https://huggingface.co/docs/transformers/perf_train_special)
- MPS training can be slower than CPU because of CPU-MPS data transfer overhead. — [Apple dev forum](https://developer.apple.com/forums/thread/735997); [PyTorch forum](https://discuss.pytorch.org/t/current-state-of-mps/172212)
- Users report very slow YOLO training with poor GPU utilization on an M3 Max, and "reaaallly slow" training on an M1 Pro with `device=mps`. — [Apple discussions](https://discussions.apple.com/thread/256057418); [Apple dev forum](https://developer.apple.com/forums/thread/756252)
- **M3 Air thermals:**
  - In a 20-minute 3DMark Wild Life Extreme run, the Air lost about 30% with the lid open and fell to 52% of peak (about a 48% drop) in clamshell mode. — [Tom's Guide](https://tomsguide.com/computing/laptops/m3-macbook-air-can-power-two-displays-but-theres-a-huge-catch-what-you-need-to-know); [Cult of Mac](https://www.cultofmac.com/news/m3-macbook-air-performance-clamshell-mode)
  - The CPU hit 114°C, settling to about 100°C after throttling. — [Tom's Hardware](https://www.tomshardware.com/laptops/macbooks/m3-macbook-air-hits-eye-popping-114-degrees-celsius-in-stress-test-and-didnt-melt)
  - The Air was about 25% slower than the M3 MacBook Pro under sustained load (corrected from an initial 33%). — [Wccftech](https://wccftech.com/m3-macbook-air-severely-throttles-under-load/); [iPhone Mania](https://iphone-mania.jp/news-577051/amp/)
  - An external heatsink still left about a 10% GPU drop. — [Notebookcheck](https://www.notebookcheck.net/External-heatsink-helps-MacBook-Air-with-Apple-M3-achieve-significantly-better-performance.814308.0.html)
- jax-metal is experimental. A 2024 forum thread calls it broken. — [Apple JAX page](https://developer.apple.com/metal/jax/); [Apple forum](https://developer.apple.com/forums/thread/743350)
- Simulator-specific issues: MetaDrive Panda3D rendering on M1, the PyBullet arm64 build, ViZDoom needing an arm64 Python, Gazebo's Protobuf ABI and Sequoia-only bottles, and Habitat having no EGL on Mac. All are cited in section 1.

### Inferences
- **Inference:** Export to CoreML (`yolo export format=coreml`) so the Neural Engine does the work and GPU heat drops. Benchmark after 10 minutes of warm-up, not on a cold start.
- **Training:** Fine-tune small models for a few epochs locally, and run long or full-dataset training on Colab (T4/L4). Keep the lid open and avoid clamshell mode during training.
- **Memory:** Unified 16GB is shared by the OS, the simulator, the detector and any VLM. Avoid running CARLA-class simulators next to models.

### Gaps
- No Ultralytics GitHub issues listing specific MPS op failures were checked, for example in loss functions or NMS.
- I found no source quantifying YOLO training throughput on a base M3 Air versus a Colab T4.

### Visual-demo tooling (part d: few sources gathered; flagged as inference)
- Ultralytics has built-in tracking (ByteTrack/BoT-SORT) and video and webcam sources. These enable overlay videos with track IDs, a standard compelling demo. This is from domain knowledge and was not cited here.
- Suggested formats:
  - Side-by-side views: raw / detection / depth / segmentation.
  - Live webcam through Gradio or Streamlit.
  - Rerun.io for timeline-scrubbable multi-stream logging (camera, 3D, boxes), which fits sim-plus-perception demos well.
  - A SmolVLM narrator overlay, for which a real webcam demo exists. — [mlx-vlm-smolvlm-realtime-webcam](https://github.forks.workers.dev/davepoon/mlx-vlm-smolvlm-realtime-webcam)
- **Gap:** no sources were gathered on Gradio, Streamlit or Rerun Apple Silicon specifics or on demo best practices. All three are pure-Python or web tools and should run on macOS arm64 (inference).
