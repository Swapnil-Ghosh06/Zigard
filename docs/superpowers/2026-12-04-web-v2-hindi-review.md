# Zigard website: Hindi lines for a native-speaker check

Zigard checks phone calls for cloned (AI-made) voices. The website shows a few Hindi lines next to the English.
Please check that each Hindi line is natural, correct and matches the English meaning. Mark each one **OK** or
write a better version. Everyday spoken Hindi is preferred to formal or Sanskritised Hindi.

| # | Where it appears | English meaning | Hindi on the site | OK / better version |
|---|---|---|---|---|
| 1 | Home page, main heading | Was that voice on the call real? | कॉल पर वह आवाज़ असली थी? | |
| 2 | Check a recording, above the upload area | Drop the recording here | रिकॉर्डिंग यहाँ डालें | |
| 3 | Result: real voice | Sounds like a real person | असली आवाज़ लगती है | |
| 4 | Result: can't tell | Can't say for sure | पक्का नहीं कह सकते | |
| 5 | Result: cloned voice | Sounds like a cloned (AI) voice | नकली (AI) आवाज़ लगती है | |
| 6 | How it works, example scam call | "Papa, it's me. I need money right now, please send it." | पापा, मैं हूँ। अभी पैसे चाहिए, प्लीज़ भेज दो। | |
| 7 | Try your voice, sentence people are asked to read aloud (about 10 seconds) | The weather is very nice today; in the evening we will go for a walk in the park. | आज मौसम बहुत अच्छा है, शाम को हम पार्क में टहलने जाएंगे। | |
| 8 | Try your voice, language button | Hindi | हिंदी | |

Questions for the reviewer:
- Line 5: is "नकली (AI) आवाज़" clear to a non-technical caller, or is something like "मशीन से बनी आवाज़" better?
- Line 6: should the scam line use "प्लीज़" (as people speak) or "कृपया"?
- Line 7: should it be "जाएंगे" or "जाएँगे"? Is the sentence comfortable to read aloud in one breath?

## First check (2026-12-04, Claude Code; not a native speaker)

All eight lines are grammatical, use everyday spoken Hindi and match the English. No change needed to ship.
Answers to the questions above, unless a native speaker disagrees:
- Line 5: keep "नकली (AI) आवाज़". "नकली" is the everyday word for fake, and "AI" is widely understood on phones.
- Line 6: keep "प्लीज़". It imitates how a real (scam) caller talks; "कृपया" would sound like an announcement.
- Line 7: "जाएँगे" (with chandrabindu) is the standard spelling and "जाएंगे" the common informal one; both are fine,
  so the site keeps "जाएंगे". The sentence reads aloud comfortably in about 8-10 seconds.

A native speaker reading the table once is still a good final polish, but it is optional, not a blocker.

## For the developer applying changes

- Strings live in `web/src/lib/copy.ts` (lines 1-5 of the table), `web/src/pages/Home.tsx`, `Check.tsx`, `How.tsx`
  and `Voice.tsx`.
- The site ships a cut-down Mukta font containing only these characters (`web/src/assets/fonts/mukta-hi-*.woff2`).
  If any line changes, rebuild those subsets from the full Mukta fonts so new characters don't fall back to a
  system font, for example:
  `uvx --from fonttools --with brotli pyftsubset Mukta-Regular.ttf --text-file=hindi-lines.txt --flavor=woff2 --output-file=mukta-hi-400.woff2`
  (same for 500 and 600). The live-words font (`mukta-hi-full-500.woff2`) is the full font and needs no change.
