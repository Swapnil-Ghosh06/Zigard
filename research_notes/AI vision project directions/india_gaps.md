# Underserved India-relevant CV/ML/RL problems: gaps, players, programs, data, saturation

Scope note: researched Nov 2026 with about 15 searches. Items dated before 2024 are flagged [OLDER]. Several figures come from official or press claims that no one has verified independently; those are marked. I did not open primary tender PDFs, so "demand" evidence here means deployments, MoUs and funding rounds, not tender values.

## Q1. Which India-relevant CV problems have strong demand (gov tenders, funded startups) but weak existing solutions?

### Takeaway
The best combinations of strong demand and immature solutions are: (a) wildlife-conflict and railway-corridor detection, where governments are paying for pilots but accuracy is still below target; (b) municipal road and civic-asset condition monitoring, where many cities are running ad-hoc pilots and nobody has a standard product; (c) crowd-density analytics, where AI covered only a small share of cameras at Kumbh 2025; and (d) disaster and flood drone autonomy, where the use is mostly manual video so far. Driving in unstructured traffic has strong research interest but little startup money. Shelf, retail and construction CV already have funded incumbents.

### Cited Findings

**Wildlife and human-animal conflict (strong demand, immature tech)**
- Kerala Forest Dept + Tata Motors PV + Tata Communications signed an MoU (Jan 2026) for an AI elephant-detection and alert pilot at forest boundaries worth ₹5 crore, with possible extension to tigers and leopards. — [Deshabhimani](https://www.deshabhimani.com/deshabhimani-english-/kerala-news/kerala-ai-elephant-surveillance-human-wildlife-conflict-12118)
- Gudalur (Nilgiris, TN), Dec 2025: a command centre with 46 solar-powered AI thermal cameras. The DFO says the target is 92% accuracy before alerts go straight to the public, and he expects to reach it in about a year. This means the system is still below target. — [Onmanorama](https://www.onmanorama.com/news/kerala/2025/12/20/ai-camera-network-human-wildlife-conflict-gudalur.amp.html)
- Kerala "AI smart Ele-fence" was installed in Mullaringad (Oct 2026) after a Wayanad pilot. — [Onmanorama](https://www.onmanorama.com/news/kerala/2026/10/05/intelligent-fencing-combats-elephant-conflict.amp.html)
- West Bengal TrailGuard AI study (30 cameras): 12 deaths and 18 serious injuries in 2019–2023, and none during the deployment. This is correlational. — [Preprints.org](https://www.preprints.org/manuscript/202406.2065/v2)
- TrailGuard AI tiger alerts in central India reached a phone about 30 s after a trigger [2023, OLDER]. — [PMC / BioScience](https://pmc.ncbi.nlm.nih.gov/articles/PMC10580963/)

**Railways (large budgets; vision is a gap next to fibre-based sensing)**
- Gajraj elephant intrusion detection runs on distributed acoustic sensing over optical fibre plus AI, not cameras. It is live on 141 route-km of NFR, with tenders awarded for 981 more route-km (1,122 total). The claimed 99.5% accuracy comes from the minister and is unverified. — [AIM](https://analyticsindiamag.com/indian-railways-introduces-gajraj-suraksha-ai-to-prevent-elephant-train-collisions/); [India Today NE, Dec 2025](https://www.indiatodayne.in/national/story/indian-railways-expands-ai-system-to-cut-wildlife-deaths-on-tracks-1321617-2025-12-24)
- Dec 2025 update: AI cameras added to alert loco pilots about 500 m ahead for elephants, lions and tigers. — [Asianet Newsable](https://newsable.asianetnews.com/amp/india/indian-railways-rolls-out-ai-to-protect-elephants-tigers-on-tracks-articleshow-ag6gyrk)
- Railways operates 3 Integrated Track Monitoring Systems that use ML and image processing on rails, sleepers and fastenings. Machine Vision Inspection System (MVIS) cameras check moving trains, and a July 2025 MoU with DFCCIL covers 4 MVIS units. An AI drone for overhead equipment (OHE) inspection with IIT Madras is "under development". A thermal-drone OHE pilot runs in Raipur division. A Rail Tech Policy and technology submission portal launched in Feb 2026. — [PIB](https://pib.gov.in/PressReleasePage.aspx?PRID=2238772); [IANS, Mar 2026](https://ianslive.in/railways-deploying-ai-based-inspection-systems-drones-other-technologies-ashwini-vaishnaw--20260312133350); [News on AIR Jul 2025](https://www.newsonair.gov.in/railways-sign-mou-to-install-ai-based-inspection-systems-to-ensure-safety)

**Road damage / municipal civic monitoring (many pilots, no standard product)**
- BMC (Mumbai) ran a 2024 e-tender for a "Pothole Tracking System" service (Jun–Oct 2024). A separate BMC RFP covers AI/ML road safety and quality monitoring, date unconfirmed. — [BMC tender PDF](https://portal.mcgm.gov.in/irj/go/km/docs/documents/Tenders/ETH/ETH_8000042688_PTS%20tender%20Notice.pdf)
- Bengaluru East City Corporation launched a CV road-monitoring and pothole initiative. — [YourStory](https://yourstory.com/ai-story/bengaluru-ai-pothole-detection-road-monitoring)
- Jammu MC mounted AI cameras on garbage trucks to spot potholes and civic issues. Gandhinagar MC plans an AI "Smart Detector Vehicle" (May 2026). — [Asianet](https://newsable.asianetnews.com/india/jammu-gets-aipowered-cameras-new-machine-to-fix-potholes-faster-articleshow-ur0bg3m); [DeshGujarat](https://deshgujarat.com/2026/05/09/ai-powered-smart-vehicle-to-patrol-gandhinagar-roads-soon-to-detect-potholes-garbage-leakages-and-more/)
- The Centre is testing AI on phone video to find damage on PMGSY rural roads. — [YourStory](https://yourstory.com/ai-story/ai-road-defects-system-rural-roads-india)
- Patna "Nagar Netra" AI patrol tender reported Sep 2025 (low-quality source, unverified). — [AI CERTs](https://www.aicerts.ai/news/nagar-netra-patnas-smart-city-ai-patrol/)

**Crowd safety (huge need; AI coverage is a small fraction of cameras)**
- Maha Kumbh 2025: about 2,700–2,750 CCTV cameras, but only about 160–328 were AI-enabled (sources disagree). Drishti IAS says putting AI on every camera "remains cost-prohibitive" and that connectivity gaps hurt the models. 500+ staff watched feeds at the control centre. — [Deccan Herald](https://www.deccanherald.com/amp/story/india%2Futtar-pradesh%2Fai-based-surveillance-to-boost-safety-of-pilgrims-at-kumbh-mela-say-officials-3417176); [Drishti IAS](https://drishtiias.com/state-pcs-current-affairs/ai-in-maha-kumbh-2025); [Business Standard](https://business-standard.com/india-news/ai-tech-to-be-used-for-crowd-management-at-mahakumbh-mela-2025-up-police-124112200226_1.html); [Gulf News / Reuters](https://gulfnews.com/world/asia/india/india-uses-ai-to-stop-stampedes-at-kumbh-mela-1.500020756)
- Gap: I found no coverage of evaluations after the Jan 2025 Mauni Amavasya stampede that said how the AI performed. I did not search this specifically.

**Disaster / flood drones (used manually; autonomy is still at trial stage)**
- Garuda Aerospace drones gave NDRF video at the SLBC tunnel collapse (Feb 2025). They were earlier used for supply drops in Assam and AP floods. — [DroneLife](https://dronelife.com/2025/02/25/garuda-aerospace-drones-aid-ndrf-in-telangana-tunnel-rescue/)
- An AGNIi / PSA office field showcase with NDRF (Varanasi) tested "autonomous drones for surveillance and payload drop". — [Invest India](https://www.investindia.gov.in/team-india-blogs/ndrf-agnii-feild-technology-showcase)
- Claims of "98% accuracy finding people in rubble" from an IIT-M drone have no primary source. Treat them as unverified. — [Industrial Automation India](https://www.industrialautomationindia.in/news/india-flood-response-drones-iot-scada-himalayas)

**Agriculture drones (hardware subsidised; the analytics layer is thin)**
- Namo Drone Didi: 80% central assistance, capped at ₹8 lakh, for 15,000 women's SHGs over FY24-25 to FY25-26. In FY23-24, 1,094 drones were distributed, 500 of them under the scheme. Use is mainly spraying (NCAP survey). — [Angel One summary](https://www.angelone.in/news/economy/namo-drone-didi-scheme-implementation-empowers-15-000-women-shgs-with-agri-tech); [NCAP Policy Brief 65, Jun 2025](https://ncap.res.in/pdf/publication/policy-briefs/Policy-Brief-65-date-29-6-2025.pdf)
- A ground report (Jun 2026) says Drone Didis in MP are limited by battery life. — [Feminism in India](https://feminisminindia.com/2026/06/04/madhya-pradesh-namo-drone-didi-limits-battery/)
- Digital Crop Survey (AgriStack): Kharif 2025 covered 604 districts and 28.5 crore+ plots, using geofencing plus AI image processing to validate submissions. The National Pest Surveillance System takes geotagged farmer photos for AI pest detection. — [PIB](https://pib.gov.in/PressReleasePage.aspx?PRID=2225978); [MicroSave](https://www.microsave.net/2025/11/25/building-blocks-of-agristack-crop-sown-registry/); [Sarvam DCS story](https://www.sarvam.ai/stories/dcs)

**Unstructured driving (strong research interest; startup money is modest)**
- Swaayatt Robots (Bhopal): $4M seed in Jun 2024 at a claimed valuation of about $151M. About $7M raised in total. Its "Level 5" claim is unverified. — [Inc42](https://inc42.com/?p=461622); [Entrepreneur](https://www.entrepreneur.com/en-in/news-and-trends/swaayatt-robots-gains-usd-4-mn-to-propel-ai-and-autonomous/475367)
- iRASTE (Nagpur; Intel, IIIT-H INAI, CSIR-CRRI, NMC, Mahindra): ADAS collision warning on city buses. INAI's page says the project concluded at a "#RoadAhead" event (photo dated May 2024). — [INAI iRASTE](https://inai.iiit.ac.in/iraste-nagpur.html); [PIB 2022, OLDER](https://pib.gov.in/PressReleasePage.aspx?PRID=1827881)
- IISc Urban Vision Hackathon (Jun 2025): "most existing AI models are trained on Western data and fail to adapt to Indian roads". 630+ teams annotated 15 Indian vehicle classes. — [IISc KIAC](https://kiac.iisc.ac.in/urban-vision-hackathon/)
- IIT Madras Road Safety Hackathon 2026 (deadline 31 May 2026) covers AI, CV and enforcement. — [CoERS IITM](https://coers.iitm.ac.in/?p=281625)
- IndiaAI "Transforming Governance" challenge with AP RTGS lists CV, traffic and urban infrastructure, but wants already-deployed solutions. — [AIKosh](https://aikosh.indiaai.gov.in/home/competitions/details/f9331849-3083-4aae-9a80-c4f7d58ab2e5)

**Funded incumbents (demand is real, but it is harder for a newcomer to win)**
- Construction: Contineu (Bengaluru) raised a $1.2M seed (May 2025, SenseAI) for helmet-mounted 360° cameras and 3D CV. Its focus is quality first, with safety as an expansion. Track3D (US/Hyderabad) raised a $10M Series A. — [Entrepreneur](https://www.entrepreneur.com/en-in/news-and-trends/contineu-raises-usd-12mn-in-seed-funding-round/492266); [YourStory](https://yourstory.com/ai-story/ai-startup-track3d-series-a-funding-ironspring-zacua-ventures)
- Retail shelf: ParallelDots ShelfWatch (about $6.5M raised; $4.5M Series A in 2022) and Infilect (about $2.67M; last raise Feb 2026). Neither has a visible kirana-specific product. — [CB Insights Infilect](https://www.cbinsights.com/company/infilect-technologies/financials); [Outlook](https://www.outlookindia.com/business-spotlight/how-paralleldots-is-utilising-ai-to-impact-the-fmcg-industry-news-261314)
- Waste: Recykal (Hyderabad; AI material classification; latest round $18–23M, sources conflict). ECOWRAP (Jaipur) does AI sorting after collection. — [NITI Frontier Tech](https://frontiertech.niti.gov.in/story/ai-and-data-are-bringing-millions-of-tonnes-of-waste-back-into-circulation/); [DealStreetAsia](https://www.dealstreetasia.com/stories/ajay-parekh-recykal-486237); [Inc42 ECOWRAP](https://inc42.com/startups/how-jaipurs-ecowrap-is-using-ai-to-make-waste-segregation-sustainable/)
- Last-mile robots: Ottonomy (Sunnyvale HQ, Noida production) moved away from food delivery to logistics and healthcare. It has a Hyderabad airport pilot and a Skye Air drone tie-up, and launched Ottumn.AI at the India AI Impact Summit 2026. I found no evidence of robots operating in dense Indian residential lanes. — [Inc42](https://inc42.com/startups/how-ottonomy-robots-are-mapping-last-mile-delivery-with-contextual-ai/); [YourStory Sep 2026](https://yourstory.com/2026/09/ottonomy-is-building-robots-for-real-world-logistics)

### Inferences
- **Top gap 1: human-wildlife conflict and rail-corridor vision.** Paid government pilots exist (₹5 cr in Kerala, the Gudalur centre, Railways extending AI cameras to lions and tigers), yet official accuracy is still below the 92% target. The hard technical problems (night/thermal imagery, rare-event detection, false-alarm cost, edge compute on solar power) have no dominant vendor. Railways uses fibre acoustic sensing, so a camera or thermal fusion layer that confirms or rejects acoustic alarms is an open niche.
- **Top gap 2: municipal "civic-asset patrol" from vehicles that already drive the roads** (garbage trucks, buses). Jammu, Gandhinagar, Bengaluru, Mumbai, Patna and PMGSY are each doing one-off pilots. A startup could sell one product that covers pothole, garbage, encroachment, streetlight and manhole detection, linked to contractor and tender IDs. Pothole detection alone is saturated; the combined workflow is not.
- **Top gap 3: low-cost crowd analytics retrofitted onto existing CCTV.** At Kumbh only about 6–12% of cameras had AI, and cost and connectivity were the stated barriers. Cheap edge models for density and flow and for predicting surges could fill that gap.
- **Agriculture:** the subsidised drone fleets (Drone Didi, Kisan drones) only spray. Analytics that let these SHGs sell crop-health scouting or verification for AgriStack/DCS or insurance is an underserved layer, but monetisation is uncertain.
- Last-mile robots in dense lanes and full self-driving look commercially premature in India. They are good research and portfolio vehicles, but weak paths to a startup for a student.

### Gaps
- I could not find actual tender values or counts on GeM or CPPP for AI pothole, crowd or wildlife systems. They need a direct search of the e-procurement portals.
- Smart Cities Mission ICCC AI spend, Drone Shakti specifics and Kisan drone usage numbers were not researched in depth.
- No source evaluated how the Kumbh AI performed during the Jan 2025 stampede.
- No independent accuracy figures for Gajraj, the Gudalur cameras or Kerala.

## Q2. Which are clearly oversaturated with student projects?

### Takeaway
Helmet detection, pothole detection with YOLO, generic waste classification and basic crowd counting are heavily tutorialised. Roboflow Universe has many workspaces literally named "final-year-project". These topics will not stand out unless the student adds a deployment, a workflow or a novel twist specific to India.

### Cited Findings
- Roboflow Universe hosts many helmet / no-helmet rider datasets under workspaces named "final-year-project", some with only about 232 images. — [Roboflow example 1](https://universe.roboflow.com/final-year-project-e1j6i/helmet-detection-zktr7-g674z); [Roboflow example 2](https://universe.roboflow.com/final-year-project-cstuw/helmet_detection_final); [Roboflow rider helmet](https://universe.roboflow.com/gw-khadatkar-and-sv-wasule/helmet-and-no-helmet-rider-detection)
- Packaged helmet-detection YOLO course projects exist, such as Educative's YOLOv5 project on about 5k images. — [Educative](https://educative.io/projects/safety-helmet-detection-based-on-yolov5)
- Pothole detection is also a citizen and hobbyist project: a Bengaluru engineer's dashcam AI app got national press (Aug 2026), which shows the barrier to entry is low. — [Business Today](https://www.businesstoday.in/technology/artificial-intelligence/story/bengaluru-engineer-builds-ai-system-that-detects-potholes-and-prepares-complaints-549579-2026-08-17)
- RDD2022's CRDDC challenge top F1 was about 76.9% across 6 countries, so benchmark work is mature [2022, OLDER]. — [CRDDC paper](https://arxiv.org/pdf/2211.11362)

### Inferences
- Saturated: helmet / triple-riding detection, pothole bounding boxes, plastic/paper/metal waste classifiers, PPE detection on construction sites, number-plate recognition, and crowd counting on ShanghaiTech.
- Not saturated: anything that needs (a) thermal or night imagery, (b) rare-event detection with false-alarm economics, (c) closed-loop control such as drones or robots, (d) multi-agent behaviour in unstructured traffic (negotiation, intent), or (e) integration with a civic workflow such as contractor attribution or SLA tracking.

### Gaps
- I found no quantitative survey of how many Indian final-year projects cover these topics. The saturation judgement rests on Roboflow and tutorial prevalence, not on counts.

## Q3. Which have public datasets so a student can start without data collection?

### Takeaway
Unstructured driving (the IDD family) and road damage (RDD2022, which includes India) have strong public Indian data. Wildlife has public camera-trap data, but little of it is India-specific conflict-zone data. Crowd, rail and drone flood data for India are scarce. That scarcity is a moat if a student collects data, and a barrier if not.

### Cited Findings
- IDD (IIIT-H CVIT): 10,004 images, 34 classes, 182 drive sequences, with a 4-level label hierarchy and a "drivable non-road" class [2019, OLDER]. — [IDD paper](https://ar5iv.labs.arxiv.org/html/1811.10200)
- IDD-3D: LiDAR plus multi-camera, 12k annotated LiDAR frames [2022, OLDER]. — [IDD-3D](https://ar5iv.labs.arxiv.org/html/2210.12878)
- IDD-X (2024): dual-view video of dense unstructured traffic, with 697K boxes and 9K important-object tracks for explainability. — [arXiv 2404.08561](https://www.arxiv.org/pdf/2404.08561)
- IDD-PeD (ICRA 2025): pedestrian intention and trajectory in unstructured traffic, including occlusion and unsignalised crossings. — [CVIT IDD-PeD](https://cvit.iiit.ac.in/research/projects/cvit-projects/iddped)
- RDD2022: 47,420 images from 6 countries including India, 55k+ damage instances in 4 classes (including potholes). Available on Figshare. — [arXiv 2209.08538](https://arxiv.org/abs/2209.08538); [Figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)
- IISc Urban Vision Hackathon produced crowd-annotated data for 15 Indian vehicle classes. Whether it is public is unconfirmed. — [IISc KIAC](https://kiac.iisc.ac.in/urban-vision-hackathon/)

### Inferences
- **Ready to start:** unstructured traffic (IDD, IDD-X, IDD-PeD) and road damage (RDD2022 India subset). Helmet and waste data are plentiful but saturated.
- **Needs collection, which is a moat:** railway OHE and track defects, wildlife conflict thermal imagery near Indian villages, Indian crowd surges, aerial flood imagery, and kirana shelf images.
- Simulators (CARLA, AirSim) can stand in for flood and drone or driving data at the start. That is an inference; I did not research India-specific sim assets.

### Gaps
- I did not verify the licences of the IDD datasets (they historically need registration) or check for public Indian crowd, wildlife or railway datasets on Kaggle or Papers with Code.

## Q4. Which would let the student reuse RL/agent skills (exploration, memory, partial observability)?

### Takeaway
The strongest RL fits are: (1) negotiation and motion planning in unstructured traffic (the Swaayatt-style problem, with IDD-PeD and IDD-X for intent modelling); (2) autonomous drone search and coverage for flood or disaster response, a POMDP with exploration and memory where NDRF use is still manual; (3) active patrol or camera-scheduling policies for wildlife corridors or crowds, where limited edge compute and PTZ attention must be allocated under partial observability; and (4) route and patrol planning for municipal survey vehicles to maximise road coverage.

### Cited Findings
- Swaayatt uses RL for navigation policies under "stochastic and adversarial traffic". About 70% of its research is motion planning and decision-making under uncertainty, and it demonstrated bidirectional negotiation on single-lane roads (2023). Its vehicles use off-the-shelf cameras. — [AIM](https://analyticsindiamag.com/india-autonomous-swaayatt-robots-funding-3-million/); [The Batch](https://www.deeplearning.ai/the-batch/indian-self-driving-car-startups-tackle-chaotic-roads); [Sanjeev Sharma, Medium](https://medium.com/@sanjeev.sharma.iitr/introducing-bidirectional-negotiation-to-the-world-of-autonomous-driving-biologically-inspired-63a7896241e6)
- NDRF and AGNIi trialled autonomous surveillance and payload-drop drones. Current deployments are mostly video and supply drops. — [Invest India](https://www.investindia.gov.in/team-india-blogs/ndrf-agnii-feild-technology-showcase); [DroneLife](https://dronelife.com/2025/02/25/garuda-aerospace-drones-aid-ndrf-in-telangana-tunnel-rescue/)
- Ottonomy's Ottumn.AI orchestrates handoffs between ground robots and drones in congested cities, a multi-agent coordination problem. — [Robotics247](https://www.robotics247.com/article/ottonomy-unveils-platform-connecting-robots-drones-and-smart-infrastructure-on-nvidia)
- Drone Didi operations are constrained by battery, which makes energy-aware coverage planning relevant. — [Feminism in India](https://feminisminindia.com/2026/06/04/madhya-pradesh-namo-drone-didi-limits-battery/)

### Inferences
- **Best student projects that stand out and could become startups (my synthesis):**
  1. *Wildlife-corridor early warning with active sensing.* Thermal and RGB detection plus an RL or bandit policy for PTZ attention or alert thresholds that trades missed detections against false alarms. Buyers include Kerala and TN forest departments and Railways.
  2. *Fleet-mounted civic-asset patrol.* Fine-tune on RDD2022 India, add multi-class civic issues and contractor/tender linkage, and use RL or optimisation for routing coverage of survey vehicles. Buyers include ULBs (urban local bodies) and smart-city SPVs.
  3. *Flood or disaster drone search agent in simulation.* A POMDP with exploration, memory and battery limits; target AGNIi or NDRF-style trials.
  4. *Intent and negotiation planner on IDD-PeD and IDD-X.* Research-grade and good for papers; the startup path is weaker.
  5. *Edge crowd-surge forecasting for existing CCTV.* Partial observability across cameras; the next big gathering is a natural target (Nashik Simhastha Kumbh 2027, from my background knowledge, not verified here).
- Avoid as standalone projects: helmet, pothole bounding boxes, waste classification and PPE detection, because they are saturated.

### Gaps
- I found no Indian funding round specifically for drone disaster autonomy or crowd-analytics startups, so the strength of the startup path in those areas is unverified.
- I did not research existing Indian crowd-analytics vendors or Kisan drone analytics startups (e.g. Garuda, IoTechWorld, Marut) in depth.
