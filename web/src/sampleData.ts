import type { AnalyzeResponse, PeakPair, Verdict, WindowLevel } from "./types";

/**
 * Bilingual copy pairs from the Zigard design spec.
 * Note: all Hindi Devanagari strings must be reviewed by a native speaker before release.
 */
export const HERO_HINDI = "कॉल पर वह आवाज़ असली थी?";
export const DROPZONE_HINDI = "रिकॉर्डिंग यहाँ डालें";

export const VERDICT_HINDI: Record<Verdict, string> = {
  likely_real: "असली आवाज़ लगती है",
  unsure: "पक्का नहीं कह सकते",
  likely_cloned: "नकली (AI) आवाज़ लगती है",
};

export const LEVEL_WORDS: Record<WindowLevel, string> = {
  real: "sounds real",
  unsure: "slightly unusual",
  cloned: "sounds machine-made",
  silence: "silence",
};

export const SAMPLE_REAL_URL = "/samples/real-hindi.m4a";
export const SAMPLE_REAL_NAME = "real-hindi-call.m4a";
export const SAMPLE_CLONED_URL = "/samples/cloned-hindi.wav";
export const SAMPLE_CLONED_NAME = "cloned-hindi-call.wav";

/**
 * Measured on F21 v2 (`runs/2026-12-03-xlsr-head-v2-v4`) for `SAMPLE_REAL`
 * (`844424930324980-261-f.m4a`) so the landing-page example strip renders immediately.
 */
export const EXAMPLE_REAL_RESULT: AnalyzeResponse = {
  verdict: "likely_real",
  headline: "Sounds like a real person",
  reason: "None of the recording sounded machine-made to the model.",
  notes: [
    "Short recording: results on less than 10 seconds of speech are less reliable.",
    "Built for Hindi phone calls. English and other languages give more \"can't tell\" results.",
    "A research prototype: don't use it as the only basis for a decision.",
  ],
  seconds: 4.43,
  timeline: [
    { start_s: 0.0, end_s: 4.0, level: "real" },
    { start_s: 0.38, end_s: 4.38, level: "real" },
  ],
  suspicious: [],
  model: { id: "v2", label: "v2 (current)" },
};

export const EXAMPLE_REAL_PEAKS: PeakPair[] = [
  [-0.355, 0.939], [-0.014, 0.017], [-0.011, 0.011], [-0.016, 0.01], [-0.015, 0.014],
  [-0.009, 0.023], [-0.007, 0.012], [-0.013, 0.01], [-0.01, 0.016], [-0.013, 0.011],
  [-0.0, 0.0], [-0.004, 0.002], [-0.005, 0.005], [-0.005, 0.005], [-0.006, 0.006],
  [-0.007, 0.005], [-0.006, 0.005], [-0.019, 0.005], [-0.027, -0.007], [-0.26, -0.017],
  [-0.444, -0.223], [-0.508, -0.407], [-0.489, -0.39], [-0.417, -0.339], [-0.363, -0.292],
  [-0.297, -0.227], [-0.25, -0.186], [-0.205, -0.155], [-0.166, -0.121], [-0.126, -0.091],
  [-0.104, -0.069], [-0.073, -0.054], [-0.059, -0.044], [-0.056, -0.042], [-0.046, -0.03],
  [-0.279, 0.102], [-0.317, 0.125], [-0.255, 0.198], [-0.284, 0.176], [-0.296, 0.201],
  [-0.282, 0.224], [-0.455, 0.268], [-0.399, 0.284], [-0.377, 0.24], [-0.351, 0.236],
  [-0.339, 0.229], [-0.23, 0.241], [-0.072, 0.08], [-0.149, 0.131], [-0.265, 0.291],
  [-0.456, 0.342], [-0.375, 0.313], [-0.316, 0.294], [-0.233, 0.27], [-0.117, 0.1],
  [-0.189, 0.202], [-0.1, 0.144], [-0.099, 0.104], [-0.075, 0.069], [-0.02, 0.036],
  [-0.02, 0.023], [-0.026, 0.03], [-0.025, 0.024], [-0.61, 0.097], [-0.506, 0.102],
  [-0.475, 0.95], [-0.096, 0.948], [-0.181, 0.479], [-0.254, 0.234], [-0.57, 0.554],
  [-0.603, 0.529], [-0.626, 0.588], [-0.522, 0.482], [-0.222, 0.191], [-0.18, 0.183],
  [-0.605, 0.632], [-0.722, 0.725], [-0.54, 0.557], [-0.457, 0.459], [-0.421, 0.303],
  [-0.487, 0.336], [-0.463, 0.372], [-0.421, 0.462], [-0.321, 0.358], [-0.317, 0.293],
  [-0.142, 0.167], [-0.468, 0.486], [-0.439, 0.489], [-0.472, 0.494], [-0.626, 0.63],
  [-0.818, 0.742], [-0.453, 0.353], [-0.472, 0.4], [-0.398, 0.419], [-0.386, 0.395],
  [-0.441, 0.47], [-0.419, 0.457], [-0.205, 0.221], [-0.159, 0.271], [-0.279, 0.308],
  [-0.204, 0.328], [-0.039, 0.034], [-0.053, 0.058], [-0.027, 0.033], [-0.031, 0.033],
  [-0.378, 0.328], [-0.25, 0.213], [-0.255, 0.252], [-0.094, 0.071], [-0.077, 0.094],
  [-0.432, 0.321], [-0.412, 0.336], [-0.41, 0.393], [-0.137, 0.163], [-0.087, 0.11],
  [-0.429, 0.418], [-0.438, 0.388], [-0.416, 0.434], [-0.549, 0.554], [-0.574, 0.587],
  [-0.415, 0.441], [-0.248, 0.3], [-0.134, 0.144], [-0.076, 0.088], [-0.065, 0.075],
  [-0.084, 0.126], [-0.448, 0.31], [-0.439, 0.332], [-0.479, 0.481], [-0.411, 0.414],
  [-0.402, 0.397], [-0.42, 0.378], [-0.579, 0.537], [-0.644, 0.581], [-0.48, 0.441],
  [-0.487, 0.464], [-0.361, 0.359], [-0.293, 0.297], [-0.115, 0.126], [-0.239, 0.31],
  [-0.411, 0.375], [-0.181, 0.155], [-0.159, 0.19], [-0.125, 0.205], [-0.079, 0.069],
  [-0.045, 0.058], [-0.053, 0.119], [-0.301, 0.253], [-0.225, 0.179], [-0.195, 0.18],
  [-0.146, 0.117], [-0.075, 0.081], [-0.054, 0.057], [-0.056, 0.053], [-0.051, 0.056],
  [-0.023, 0.016], [-0.011, 0.018], [-0.017, 0.02], [-0.022, 0.02], [-0.016, 0.015],
];

export const REPO_GITHUB_URL = "https://github.com/Swapnil-Ghosh06/Zigard";
export const RESULTS_F21_URL = `${REPO_GITHUB_URL}/blob/main/docs/results/f21-results.md`;
export const RESULTS_F22_URL = `${REPO_GITHUB_URL}/blob/feat/f22/docs/superpowers/plans/2026-12-03-zigard-f22-real-world-recordings.md`;
export const LICENCES_URL = `${REPO_GITHUB_URL}/blob/main/docs/licences.md`;
export const PITCH_URL = `${REPO_GITHUB_URL}/blob/main/docs/pitch/one-pager.md`;
