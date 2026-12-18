# PoseGuard motion study

## Try the static tour

Open the [live tour](https://louis93621.github.io/poseguard/) on GitHub Pages. The [Pages workflow](../.github/workflows/pages.yml) publishes it from `site/` after each change to that folder on `main`.

To run it locally, download the `poseguard-tour` artifact from a successful PoseGuard workflow run, or use the files committed under [site/](../site/). Keep the files together. From the folder containing `index.html`, run the following command and open [the local page](http://127.0.0.1:8080/).

```bash
python -m http.server 8080 --bind 127.0.0.1
```

The live and local copies are the same files. The tour needs no Python packages, model, backend or network connection beyond the server that delivers its files. Use the timeline with a pointer, arrow keys, Home or End. Playback starts only on request and pauses when the page becomes hidden.

## Read the sequence

The [bed example](../sample_data/Fall/Bed/B_D_0001_keypoints.csv) has 76 observed poses. The timeline counts observations. The frame label follows the original frame numbers, which contain gaps. Playback allows 100 ms per source frame to make movement easier to inspect. Grey outlines show poses 6, 15 and 28 observations earlier when available. The bone-white pose shows the current sample, with its left limbs dashed in a cooler grey. The drawing omits joints with missing coordinates or confidence below 0.20.

The demo random forest scores the source CSV before the script rounds coordinates for display. Its first 30 observations form a complete window. The score then updates every 10 observations. The page displays the latest completed window and never interpolates a score. Marks W1 to W5 on the timeline show where each scored window ends, and the readout compares the latest score with the 0.50 demo threshold. These five raw scores do not represent five separate fall events. The live pipeline also tracks consecutive windows, peaks and cooldowns.

After training and activating the [demo release](deployment.md), refresh the sample from the repository root.

```bash
python scripts/build_sample.py --registry models
```

To refresh the README screenshot after a change to `site/`, run `node scripts/capture_site.cjs` with `playwright-core` installed and `CHROME_PATH` pointing to Chrome, as for the [site check](../scripts/check_site.cjs). It writes `docs/project-page.png` at 1440 by 820 pixels. The other two README images have their own scripts. For the Reviewer console, start the replay command in the [README](../README.md) with a new `--events-db` file, so the first pass of the clip gives a single pending event. While it plays, `node scripts/capture_reviewer.cjs` reads the Reviewer console on port 8010, waits until the event state reads Confirmed with a score above the threshold, stops if more than two events are pending, and writes `docs/reviewer.png` at 1360 by 1214 pixels without posting any review. `node scripts/capture_analysis.cjs` runs the included bed sequence in an Analysis console started from the repository root on port 8501 and writes `docs/analysis.png` at 1360 by 878 pixels.

The benchmark table uses batch size one from the [single-client](measurements/cpu-1.json) and [four-client](measurements/cpu-4.json) runs. See the [benchmark protocol](benchmark.md) before comparing machines. The browser tests in [check_site.cjs](../scripts/check_site.cjs) check the demo scores, timeline, trail control, local assets and narrow layouts.

## Hosting boundary

Only the contents of `site/` belong on a static host. The Pages workflow copies that folder and nothing else. The page includes a descriptive title, headings, a summary, Open Graph text and source-code metadata. Its canonical link and Open Graph address name the permanent host, `https://louis93621.github.io/poseguard/`. Update both in `site/index.html` if the tour moves. Keep event history, model files, dashboards and APIs off the public host. The service sends a no-index directive, which cannot restrict access. Keep its ports on loopback or behind authenticated access.

Barlow Condensed is used for headings and panel labels, B612 for controls, copy and decimal readouts, and B612 Mono for identifiers, counters and timestamps. Commands and addresses use the platform's monospace font (Menlo, Consolas or Liberation Mono) because B612 Mono leaves a wide gap after full stops and colons, which makes `127.0.0.1` read as `127. 0. 0. 1`. The local Latin web fonts and their SIL Open Font License notices are in [site/fonts](../site/fonts/). Keep the notices with redistributed copies.
