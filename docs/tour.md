# PoseGuard motion study

## Try the static tour

Download the `poseguard-tour` artifact from a successful PoseGuard workflow run. Extract it and keep the files together. From the folder containing `index.html`, run the following command and open [the local page](http://127.0.0.1:8080/).

```bash
python -m http.server 8080 --bind 127.0.0.1
```

The same files are committed under [site/](../site/). The tour needs no Python packages, model, backend or network connection beyond the local server. Use the timeline with a pointer, arrow keys, Home or End. Playback starts only on request and pauses when the page becomes hidden.

## Read the sequence

The [bed example](../sample_data/Fall/Bed/B_D_0001_keypoints.csv) has 76 observed poses. The timeline counts observations. The frame label follows the original frame numbers, which contain gaps. Playback allows 100 ms per source frame to make movement easier to inspect. Violet outlines show poses 6, 15 and 28 observations earlier when available. The blue pose shows the current sample. The drawing omits joints with missing coordinates or confidence below 0.20.

The demo random forest scores the source CSV before the script rounds coordinates for display. Its first 30 observations form a complete window. The score then updates every 10 observations. The page displays the latest completed window and never interpolates a score. These five raw scores do not represent five separate fall events. The live pipeline also tracks consecutive windows, peaks and cooldowns.

After training and activating the [demo release](deployment.md), refresh the sample from the repository root.

```bash
python scripts/build_sample.py --registry models
```

The benchmark table uses batch size one from the [single-client](measurements/cpu-1.json) and [four-client](measurements/cpu-4.json) runs. See the [benchmark protocol](benchmark.md) before comparing machines. The browser tests in [check_site.cjs](../scripts/check_site.cjs) check the demo scores, timeline, trail control, local assets and narrow layouts.

## Hosting boundary

Only the contents of `site/` belong on a static host. The page includes a descriptive title, headings, a summary, Open Graph text and source-code metadata. Set a canonical URL once a permanent host is chosen. Keep event history, model files, dashboards and APIs off the public host. The service sends a no-index directive, which cannot restrict access. Keep its ports on loopback or behind authenticated access.

Barlow Condensed is used for headings, IBM Plex Sans for controls and copy, and IBM Plex Mono for measurements. The local Latin web fonts and their SIL Open Font License notices are in [site/fonts](../site/fonts/). Keep the notices with redistributed copies.
