# Build an Indian problem solver, not a tutorial

**Short answer:** Your best bet is a project that combines three things: the same "camera pipeline" that Indian computer vision (CV) jobs ask for, a real Indian problem that the government or companies are already paying to solve, and a small piece of decision-making AI that uses your ViZDoom reinforcement learning (RL) experience. The project I rank first is an **elephant and leopard early-warning system for forest edges and railway tracks**. Kerala has signed a ₹5 crore pilot for exactly this, and a Tamil Nadu system is still below its 92% accuracy target. The project I rank second is a **"civic patrol" camera on garbage trucks** that finds potholes, garbage piles and broken streetlights. At least six Indian cities are running one-off pilots of this, and none has a standard product. Both run on your MacBook Air M3. Small detection models run at about 9 milliseconds per frame on its built-in graphics chip, and public Indian datasets exist for the road project. Pick by what you enjoy: wildlife (most "wow", most open market), civic patrol (clearest buyers), or a drone search-and-rescue RL agent (closest to your ViZDoom work). Avoid the classic student projects: helmet detection, a pothole detector on its own, vehicle counting and speed, PPE detection, waste sorting and leaf-disease classification. Thousands of copies of these exist, and free tutorials give you the whole code.

## Where companies are hiring and spending in 2025-2026

The money is going to **camera AI that is tied to a number a business cares about**: fewer defective parts, more X-rays read per hour, fewer injuries. It is moving away from "magic" consumer demos. Checkout-free shopping is the clearest warning. Amazon pulled Just Walk Out from most Amazon Fresh stores in 2024 ([Axios](https://www.axios.com/2024/04/03/amazon-walk-out-grocery-stores-ai-technology)), and Standard AI moved from autonomous checkout to analytics on ordinary store cameras ([VentureBeat](https://venturebeat.com/ai/exclusive-standard-ai-shifts-focus-to-computer-vision-analytics-for-retailers-now-valued-at-1-5-billion)). Roboflow studied 200,000 projects on its platform. It found that **68% of manufacturing projects are about reducing defects and 66% of healthcare projects are about imaging and diagnosis** ([Roboflow 2026](https://roboflow.com/blog/vision-ai-trends-2026)). It also found that **43% of company models were trained on fewer than 1,000 images** ([Roboflow 2025](https://blog.roboflow.com/vision-ai-trends/)). Real industry work is small-data work, which is good news for a student.

The table below lists the main areas. "Technique" means the standard methods you see in job posts and company blogs.

| Area | Who is spending (examples) | Industry-standard techniques |
|---|---|---|
| CCTV / video analytics (India's largest CV job pool) | Staqu (about 700 cameras across 70 UP prisons), Wobot, Awiros ([Digit](https://www.digit.in/news/general/uttar-pradesh-government-partners-with-staqu-to-introduce-ai-based-video-analytics-platform-jarvis-i-50967.html)) | Object detector (YOLO / RF-DETR) → multi-object tracker (ByteTrack, DeepSORT) → speed-up for NVIDIA chips (TensorRT, DeepStream) → live camera streams (RTSP) ([foundit](https://www.foundit.in/job/video-analytics-engineer-ani-calls-india-private-limited-hyderabad-secunderabad-telangana-59573329), [Glassdoor](https://www.glassdoor.co.in/Job/senior-computer-vision-algorithm-engineer-jobs-SRCH_KO0,41.htm)) |
| Factory and process-industry vision | Ripik.ai (revenue up about 92% in FY25, aggregator figure) ([Indian Startup Times](https://www.indianstartuptimes.com/?p=27390)); Frinks AI ($5.4M round) ([YourStory](https://yourstory.com/ai-story/manufacturing-ai-startup-frinks-ai-54-million-prime-ventures-partners/)) | Anomaly detection (PatchCore), defect detection, operator feedback loops |
| Medical imaging | Qure.ai, which went from 19 to **26 FDA-cleared uses** between Oct 2025 and Feb 2026 ([BusinessWire](https://www.businesswire.com/news/home/20260226643266/en)) | Detection and localisation, testing on hospitals the model has not seen, regulatory change plans |
| Robotics / robot arms | Path Robotics, NVIDIA, 1X; in India CynLr and Addverb ([The Robot Report](https://www.therobotreport.com/cynlr-raises-series-a-funding-to-realize-robot-vision-for-universal-factory/)) | Imitation learning (diffusion policy, action chunking), RL fine-tuning, training in simulation ([Path Robotics](https://jobs.drivecapital.com/companies/path-robotics/jobs/76632711-machine-learning-engineer-robot-learning-loco-manipulation)) |
| Self-driving | Waymo, Tesla, Wayve; in India Minus Zero and Swaayatt | Large end-to-end models, "world models" used as learned simulators, 3D occupancy maps ([Waymo](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)) |
| Drones | Skydio (army and NATO deals); ideaForge (record ~₹530 Cr in orders in FY26) ([sUAS News](https://www.suasnews.com/2026/05/ideaforge-reports-its-strongest-quarterly-performance-in-q4-with-inr-141-cr-revenue-and-inr-60-cr-pat-with-the-highest-ever-annual-order-bookings-of-inr-530-cr-in-fy26-signalling-a-strong-fy27-outl/)) | Camera-based navigation without GPS (visual-inertial odometry), small fast control networks ([Skydio](https://www.skydio.com/autonomy)) |
| Sports analytics | ReSpo.Vision (EUR 4.2M), SportAI ($3M) ([Tech.eu](https://tech.eu/2025/06/10/respovision-raises-eur42m-to-redefine-the-sports-viewing-experience/)) | Player tracking, mapping the camera view onto a top-down pitch (homography), event detection |

The most useful pattern for you is the **"standard pipeline"** that appears again and again in Indian job posts. Each step, in plain words:

1. A **detector** draws boxes around objects.
2. A **tracker** gives each object an ID that stays the same from frame to frame.
3. A **speed-up step** shrinks the model so it runs fast on cheap hardware (TensorRT for NVIDIA chips; CoreML is Apple's equivalent).
4. A **rules layer** turns the tracks into events, such as "a person entered the danger zone for 10 seconds".
5. An **alert or dashboard** shows those events to a person.

A Delhi brewery-monitoring role, a Hyderabad video-analytics role and a Pune technical-lead role all ask for parts of this chain ([Weekday](https://jobs.weekday.works/ai-computer-vison-engineer-at-juniper-outdoor-4410836732), [aijobs](https://aijobs.net/job/technical-lead-engineer-computer-vision-pune-india-213417/)). If your project shows this whole chain working end to end, your resume will match what these employers ask for.

In robotics and self-driving, the hottest ideas are different: **imitation learning** (the robot learns by copying human demonstrations), **RL fine-tuning** on top of it, and **world models** (a neural network that learns to predict what happens next, then gets used as a practice simulator). Tesla's main public message was that a model scoring well on recorded data does not guarantee it drives well when it actually controls the car ([36kr](https://eu.36kr.com/en/p/3519984081869697)). In other words, test your agent while it is actually acting, not only on recorded clips. Your ViZDoom experience fits here. Memory, exploration and partial observability (the agent can't see everything at once) are exactly what drone navigation and world-model agents need ([TU Delft MAVLab](https://mavlab.tudelft.nl/?p=3518)).

One limit on this evidence: the job-post sample is about 8 Indian postings, not a large count. Also, newer tools such as SAM (segmentation), Grounding DINO and YOLO-World did not appear in those posts by name. In practice they are mostly used to **auto-label data quickly**. That is still worth showing, but as a helper step, not the headline.

## What your MacBook Air can and cannot do

Your laptop is good at **running** small vision models and weak at **training** big ones. On a MacBook Air M3 with 16GB, the small YOLO11n model takes about **9 ms per frame on the Mac's graphics chip (MPS)**. Converted to Apple's CoreML format, it runs at about **50 frames per second** end to end. The medium model runs at about 22-28 FPS ([YOLO benchmarks on MacBook Air M3](https://yolo.hexdocs.pm/macbook_air_m3.html)). Depth Anything V2 Small, which estimates distance from a single camera, takes about 25-33 ms per frame on M-series chips through CoreML ([Apple](https://huggingface.co/apple/coreml-depth-anything-v2-small)). That is enough for a smooth live demo of detection plus tracking, and a slower but usable demo once depth is added. SAM 2 segmentation is too slow to run on every frame (about 10-14 FPS even on a stronger M2 Max) ([HF](https://huggingface.co/avbiswas/sam2.1-hiera-tiny-mlx)). Use it only for labeling or for a few key frames.

The catch is heat. **The Air has no fan and loses about 30% of its graphics speed after 20 minutes of heavy load, and about half with the lid closed** ([Tom's Guide](https://tomsguide.com/computing/laptops/m3-macbook-air-can-power-two-displays-but-theres-a-huge-catch-what-you-need-to-know)). Users also report YOLO training on MPS as very slow ([Apple forum](https://developer.apple.com/forums/thread/756252)). The practical rule is to **train on free Google Colab and run the demo on the Mac**, and to keep the lid open.

For simulators, the easy installs are **MuJoCo, highway-env, ViZDoom and Gymnasium**. ViZDoom ships ready-made Apple Silicon builds ([PyPI](https://pypi.org/project/vizdoom)), and highway-env is a plain `pip install` ([highway-env](https://highway-env.farama.org/installation)). Avoid the heavy simulators. **CARLA only runs through a Windows-emulation workaround, and its newer versions need 24GB of RAM** ([nveshaan](https://nveshaan.github.io/blog/macarla/)). Isaac Lab needs an NVIDIA GPU ([NVIDIA forum](https://forums.developer.nvidia.com/t/support-for-macos-x86-64-intel-chip-for-kit-app-template-repo/365384)). For robot arms, Hugging Face's SmolVLA is small enough to train "even on a MacBook" ([HF](https://huggingface.co/blog/smolvla)). One person trained 16 checkpoints on a single MacBook in about 20 hours ([HF model card](https://huggingface.co/Twu31/smolvla-cross-embodiment-mps)).

For data, the **India Driving Dataset (IDD)** has 10,004 labelled images from Hyderabad and Bengaluru and needs free registration. IDD-Lite is under 50MB ([IDD challenge](https://cvit.iiit.ac.in/ncvpripg19/idd-challenge)). **RDD2022** has 47,420 road-damage images from 6 countries including India ([arXiv](https://arxiv.org/abs/2209.08538)). **VisDrone** has 8,629 drone images and downloads automatically in Ultralytics ([Ultralytics](https://docs.ultralytics.com/datasets/detect/visdrone)).

## India's open gaps, and why they beat tutorials

A project stands out when **the hard part is not in any tutorial**. In the notes, that usually means one of five things:

- night or thermal images;
- rare events where every false alarm costs money or trust;
- an agent that has to make decisions (drones, patrol routes);
- messy Indian traffic;
- plugging into a real government workflow.

Here are the four strongest gaps.

**Wildlife conflict.** Governments are already paying, and the technology is not yet good enough. Kerala's forest department signed a **₹5 crore AI elephant-detection pilot** with Tata companies in Jan 2026 ([Deshabhimani](https://www.deshabhimani.com/deshabhimani-english-/kerala-news/kerala-ai-elephant-surveillance-human-wildlife-conflict-12118)). Gudalur in Tamil Nadu runs 46 solar-powered AI thermal cameras, but alerts can't go straight to the public until accuracy reaches **92%, which officials expect to take about a year** ([Onmanorama](https://www.onmanorama.com/news/kerala/2025/12/20/ai-camera-network-human-wildlife-conflict-gudalur.amp.html)). Indian Railways' elephant system, Gajraj, uses vibration sensing through fibre-optic cable, not cameras. It is being expanded to 1,122 route-km ([India Today NE](https://www.indiatodayne.in/national/story/indian-railways-expands-ai-system-to-cut-wildlife-deaths-on-tracks-1321617-2025-12-24)). A camera that confirms or rejects those fibre alarms is an open niche.

**Road and civic monitoring.** Many cities are running separate pilots and nobody has a standard product. Mumbai's BMC put out a "Pothole Tracking System" tender ([BMC](https://portal.mcgm.gov.in/irj/go/km/docs/documents/Tenders/ETH/ETH_8000042688_PTS%20tender%20Notice.pdf)). Jammu mounted AI cameras on garbage trucks ([Asianet](https://newsable.asianetnews.com/india/jammu-gets-aipowered-cameras-new-machine-to-fix-potholes-faster-articleshow-ur0bg3m)). Gandhinagar plans an AI "Smart Detector Vehicle" ([DeshGujarat](https://deshgujarat.com/2026/05/09/ai-powered-smart-vehicle-to-patrol-gandhinagar-roads-soon-to-detect-potholes-garbage-leakages-and-more/)). The central government is testing phone-video damage detection on rural roads ([YourStory](https://yourstory.com/ai-story/ai-road-defects-system-rural-roads-india)). Pothole boxes alone are a solved student exercise. The product nobody has built is **one patrol camera that finds many kinds of problems, removes duplicates using GPS, and sends a ticket to the right contractor**.

**Crowd safety.** The need is huge and coverage is thin. At Maha Kumbh 2025, only about **160-328 of roughly 2,700 cameras had AI**, and officials said putting AI on every camera "remains cost-prohibitive" ([Drishti IAS](https://drishtiias.com/state-pcs-current-affairs/ai-in-maha-kumbh-2025), [Deccan Herald](https://www.deccanherald.com/amp/story/india%2Futtar-pradesh%2Fai-based-surveillance-to-boost-safety-of-pilgrims-at-kumbh-mela-say-officials-3417176)). Cheap models that run on existing cameras are the gap.

**Disaster drones.** Drones are still flown by hand. Garuda Aerospace drones sent video to NDRF rescuers at the Telangana tunnel collapse ([DroneLife](https://dronelife.com/2025/02/25/garuda-aerospace-drones-aid-ndrf-in-telangana-tunnel-rescue/)). Autonomous search drones are only at the trial stage ([Invest India](https://www.investindia.gov.in/team-india-blogs/ndrf-agnii-feild-technology-showcase)). Searching an area you can't fully see, with limited battery, is the same kind of problem you solved in ViZDoom.

There is also a reason to target Indian data. At the IISc Urban Vision Hackathon, organisers said **"most existing AI models are trained on Western data and fail to adapt to Indian roads"** ([IISc](https://kiac.iisc.ac.in/urban-vision-hackathon/)). Saying your model works on Indian roads is a real point of difference, not just a label.

## The ranked shortlist

The ranking weighs five things: fun, demo value, how well it matches job posts, how open the India-specific market is, and how well it runs on your laptop. Each "resume metric" names the **type** of number to report. You fill in the real value after you build and test it. Don't invent numbers.

### 1. Haathi Alert: night-time elephant and leopard early warning

| | |
|---|---|
| **One-line pitch** | A camera that spots elephants or leopards near a village or railway track at night and decides when to raise an alarm, so people aren't woken by false alarms. |
| **Real-world problem** | Human-wildlife conflict kills people and animals. Kerala's ₹5 Cr pilot and Gudalur's below-target system show the demand and the gap ([Deshabhimani](https://www.deshabhimani.com/deshabhimani-english-/kerala-news/kerala-ai-elephant-surveillance-human-wildlife-conflict-12118), [Onmanorama](https://www.onmanorama.com/news/kerala/2025/12/20/ai-camera-network-human-wildlife-conflict-gudalur.amp.html)). |
| **Industry technique** | YOLO detector fine-tuned on night/thermal-style images → ByteTrack tracker → rule "animal tracked for N seconds inside the danger zone" → **a small RL or "bandit" policy that learns when to alert and which camera to watch**. This is your ViZDoom skill applied to a real decision. Export to CoreML. |
| **Dataset / simulator** | Public camera-trap image collections. Our notes found that little of this data is India-specific, so check licences and look for Indian elephant and leopard footage. Add YouTube night clips for testing. The alert policy can be trained in a simple simulator you write yourself. |
| **Demo** | A night video plays. Boxes and IDs appear on an elephant, a map pin turns red, a phone-style alert pops up, and a counter shows "false alarms tonight: 1". |
| **Resume metric** | "Detected X% of animal crossings with Y false alarms per camera-night; alert policy cut false alarms by Z% versus a fixed threshold; runs at N FPS on a MacBook Air." |
| **Startup angle** | Forest departments (Kerala, Tamil Nadu), Railways and tea estates. Paid pilots exist, and no vendor dominates. |
| **Saturation** | **Low.** Thermal images, rare events and false-alarm cost are all missing from tutorials. |
| **Laptop feasibility** | **High** for running it (YOLO11n at about 9 ms per frame). Train on Colab. |

### 2. Kachra-to-Khadda Patrol: a civic issue scanner for vehicles that already drive the city

| | |
|---|---|
| **One-line pitch** | A dashcam on a garbage truck or bus that automatically logs potholes, garbage piles, broken streetlights and open manholes on a city map, without duplicates. |
| **Real-world problem** | Cities like Mumbai, Jammu, Gandhinagar and Bengaluru each run one-off pilots, and there is no standard product ([BMC](https://portal.mcgm.gov.in/irj/go/km/docs/documents/Tenders/ETH/ETH_8000042688_PTS%20tender%20Notice.pdf), [YourStory](https://yourstory.com/ai-story/bengaluru-ai-pothole-detection-road-monitoring)). |
| **Industry technique** | The full job-post pipeline: detector → tracker (so one pothole seen in 30 frames counts once) → GPS-based de-duplication → event rules → dashboard. Use Grounding DINO + SAM to auto-label new classes like garbage and manholes quickly. Optional: RL or route optimisation so the trucks cover the most road. |
| **Dataset / simulator** | RDD2022, India subset ([Figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)), IDD for road scenes, plus your own phone dashcam ride for testing. |
| **Demo** | Split screen: dashcam video with boxes on the left, and a live city map filling with coloured pins on the right, each with a photo and a "send to ward office" button. |
| **Resume metric** | "Logged N civic issues across 6 classes from dashcam video with X% precision; de-duplication cut repeat reports by Y%; Z FPS on device." |
| **Startup angle** | **Strongest buyer evidence.** Municipal tenders already exist. You sell software that runs on vehicles cities already own. |
| **Saturation** | **Pothole-only: very high. The full multi-issue workflow: low.** The workflow is the product. |
| **Laptop feasibility** | **High.** Data is ready, and runs are short. |

### 3. Bachao Drone: a search-and-rescue drone agent with memory

| | |
|---|---|
| **One-line pitch** | An AI drone pilot that searches a flooded area for stranded people, remembers where it has already looked, and returns before the battery dies. |
| **Real-world problem** | NDRF drones are still flown by hand. Autonomous search is only at the trial stage ([DroneLife](https://dronelife.com/2025/02/25/garuda-aerospace-drones-aid-ndrf-in-telangana-tunnel-rescue/), [Invest India](https://www.investindia.gov.in/team-india-blogs/ndrf-agnii-feild-technology-showcase)). |
| **Industry technique** | Pixel-based RL with a memory network (your ViZDoom core), an exploration bonus and a battery constraint. Optional upgrade: a small **world model (Dreamer-style)**, the same idea Wayve, Tesla and Waymo use at large scale. Add a VisDrone-trained person detector for the "eyes". |
| **Dataset / simulator** | A lightweight top-down flood map you build in Gymnasium, or MuJoCo. VisDrone for the detector ([Ultralytics](https://docs.ultralytics.com/datasets/detect/visdrone)). Avoid AirSim and CARLA on this laptop. |
| **Demo** | An animated map: the drone's path, a fog-of-war showing unexplored areas, people found turning green, and a battery bar. Next to it, a "random search" drone does worse. |
| **Resume metric** | "Found X% of survivors within the battery limit versus Y% for a lawnmower-pattern baseline; memory agent explored Z% more area." |
| **Startup angle** | Medium. NDRF and state disaster agencies run trials, but our notes found no funding rounds for Indian disaster-drone startups. Better as a portfolio piece and a research paper. |
| **Saturation** | **Low.** |
| **Laptop feasibility** | **High.** Small 2D/3D simulations train fine on CPU. |

### 4. Desi Roads Bird's-Eye View: camera-only perception for Indian traffic

| | |
|---|---|
| **One-line pitch** | Turn an ordinary dashcam video of chaotic Indian traffic into a live top-down map showing every auto, bike, cow and pedestrian and how far away each one is. |
| **Real-world problem** | Western-trained models fail on Indian roads ([IISc](https://kiac.iisc.ac.in/urban-vision-hackathon/)). Minus Zero is building a camera-only autopilot for Bengaluru ([YourStory](https://yourstory.com/2025/05/minus-zero-autopilot-system-designed-indian-conditions)). |
| **Industry technique** | YOLO fine-tuned on IDD → ByteTrack → Depth Anything V2 for distance → project everything into a bird's-eye "occupancy" grid (a top-down map of which spaces are filled), the same intermediate output Tesla's network still produces ([36kr](https://eu.36kr.com/en/p/3519984081869697)). Optional: a highway-env RL planner on top. |
| **Dataset / simulator** | IDD, IDD-X (traffic video) and IDD-PeD (pedestrian intention) ([CVIT](https://cvit.iiit.ac.in/research/projects/cvit-projects/iddped)). highway-env for RL. |
| **Demo** | Three panels: raw dashcam, boxes plus a coloured depth view, and the top-down radar-style map with moving dots. |
| **Resume metric** | "Detection mAP on IDD up X points over a COCO-pretrained baseline; tracking IDF1 of Y; full pipeline at Z FPS on a MacBook Air." |
| **Startup angle** | Weaker for a student. Fully driverless vehicles are not allowed on Indian public roads ([DigiTimes](https://apps.digitimes.com/news/a20230710VL206.html)). There is a path in driver-assist for bus and truck fleets, similar to the iRASTE Nagpur bus project ([INAI](https://inai.iiit.ac.in/iraste-nagpur.html)). |
| **Saturation** | **Moderate.** Detection alone is common. The bird's-eye map on Indian data is not. |
| **Laptop feasibility** | **Medium-high.** Estimated 15-25 FPS with depth added (an estimate, not measured). |

### 5. Bheed Guard: a crowd-surge early warning on existing CCTV

| | |
|---|---|
| **One-line pitch** | Software that watches existing temple or festival cameras and warns 1-2 minutes before a crowd becomes dangerously packed. |
| **Real-world problem** | Only about 6-12% of Kumbh 2025 cameras had AI, because of cost ([Drishti IAS](https://drishtiias.com/state-pcs-current-affairs/ai-in-maha-kumbh-2025)). |
| **Industry technique** | Crowd density estimation + optical flow (which direction people move) + a short-term forecasting model, compressed to run cheaply on the edge. The "partial view across many cameras" angle uses your partial-observability experience. |
| **Dataset / simulator** | Public crowd-counting datasets (ShanghaiTech-style; check availability), plus a crowd simulator you write yourself to create surge events. India-specific surge data is scarce, which is a barrier for you and a moat later. |
| **Demo** | A crowd video with a heat map that turns yellow, then red, and a countdown: "surge risk in 90 s". |
| **Resume metric** | "Predicted density surges X seconds ahead with Y% recall; runs N camera streams at once on a laptop." |
| **Startup angle** | Large events, temple trusts and police. Our notes did not research existing Indian crowd vendors or funding, so verify before betting on it. |
| **Saturation** | **Basic counting: high. Forecasting surges on cheap hardware: low.** |
| **Laptop feasibility** | **Medium.** Real Indian data is the weak point. |

### 6. Copycat Arm: a robot arm that learns from your demonstrations

| | |
|---|---|
| **One-line pitch** | Show a robot arm a task 10-50 times and it learns to do it on its own. Then use RL to make it more reliable. |
| **Real-world problem** | Factories want robots that can be retrained without coding. CynLr and Addverb in India are working on this ([The Robot Report](https://www.therobotreport.com/cynlr-raises-series-a-funding-to-realize-robot-vision-for-universal-factory/), [AIM](https://analyticsindiamag.com/deep-tech/addverb-thrusts-india-into-humanoid-race-betting-on-wheels-over-legs)). |
| **Industry technique** | Hugging Face LeRobot: ACT or diffusion policy (imitation learning), a SmolVLA fine-tune, then **residual RL fine-tuning**. These match job-post wording almost word for word ([Path Robotics](https://jobs.drivecapital.com/companies/path-robotics/jobs/76632711-machine-learning-engineer-robot-learning-loco-manipulation)). |
| **Dataset / simulator** | LeRobot's simulated tasks (free), or a roughly $100-250 SO-101 arm ([LeRobot notes](https://sebastiandavidlee.github.io/seb-lab/lerobot-study/)). |
| **Demo** | A video of the arm picking and placing, with success rate before and after RL fine-tuning. |
| **Resume metric** | "Raised pick-and-place success from X% (imitation only) to Y% with residual RL." For reference, one report reached 40% with 10 demos ([Classmethod](https://dev.classmethod.jp/en/articles/lerobot-so-arm101-act-training-eval/)). |
| **Startup angle** | Weak for a solo student, because hardware is expensive. Strong for getting hired at global robotics companies. |
| **Saturation** | **Moderate and rising**, since LeRobot is popular. |
| **Laptop feasibility** | **Medium.** It runs on MPS, but expect long training and some MPS-specific bugs ([GitHub issue](https://github.com/huggingface/lerobot/issues/2374)). Use Colab. |

## Avoid these: oversaturated projects

| Project | Why it won't stand out |
|---|---|
| Helmet / triple-riding detection | Roboflow has many datasets under workspaces literally named "final-year-project" ([Roboflow](https://universe.roboflow.com/final-year-project-e1j6i/helmet-detection-zktr7-g674z)) |
| Pothole detection alone | Hobbyist dashcam apps already make national news ([Business Today](https://www.businesstoday.in/technology/artificial-intelligence/story/bengaluru-engineer-builds-ai-system-that-detects-potholes-and-prepares-complaints-549579-2026-08-17)) |
| Vehicle counting / speed estimation | Roboflow gives full code (detector + ByteTrack + perspective transform) ([Roboflow](https://blog.roboflow.com/estimate-speed-computer-vision)) |
| PPE / hard-hat detection | Ultralytics publishes a step-by-step guide ([Ultralytics](https://www.ultralytics.com/blog/computer-vision-workplace-safety-ppe)) |
| Anomaly detection on MVTec AD | The benchmark is "saturated": top methods are within 1 point of each other ([arXiv](https://arxiv.org/abs/2503.21622v1)) |
| Number-plate recognition, face-mask detection, waste classifiers, people counting, leaf-disease (PlantVillage), Kaggle chest X-ray pneumonia | Clean-dataset classification is a well-worn tutorial path (judged from tutorial availability; not formally counted) |
| Football player tracking from the Roboflow soccer tutorial | Templated. If you like sports, try cricket or badminton instead |

Here is a simple test for any idea: **if a free tutorial already shows the final demo, the project won't stand out.** You can still use a saturated piece, like pothole detection, as one part of a bigger workflow (shortlist #2).

## Conclusion

Industry rewards the parts that tutorials skip: what happens after the boxes are drawn. Counting each object once with tracking, measuring false alarms instead of only accuracy scores, running on cheap hardware, and making a decision under uncertainty are what separate a resume line from a copy. That last item, deciding under uncertainty, is where your ViZDoom RL background gives you an edge most CV students don't have. The top three ideas all use it: when to raise an alert, where the drone searches next, and which route the patrol truck takes. A concrete resume line could read: "Built a night-time wildlife early-warning system using YOLO + ByteTrack + a learned alert policy, cutting false alarms by Z% at 90% detection, running at N FPS on a laptop."

Some uncertainty remains. The saturation rankings come from how many tutorials exist, not from counted GitHub repos. No actual tender values were found for wildlife or crowd systems. India-specific wildlife and crowd datasets are thin. Before committing, spend one evening checking that you can get usable data for your chosen idea. If data is the blocker, the civic patrol project is the safest start, because its datasets are public and its buyers are already writing tenders.
