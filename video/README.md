# DriveArm video production

This folder contains the editing source. The voice recordings, source captures, evaluation archives and rendered videos stay local. For a public example, see the [autonomous drive](../docs/readme/weave.gif).

With the production files present, run `./video/finale.sh preview` from the repository root to review the last 75 seconds. Run `./video/finale.sh mix` to refresh narration and assemble the full film at `video/preview/DriveArm-Final.mp4`. The first 100 seconds come from `video/preview/DriveArm.mp4`.

## Introduction

Open `watch.html` directly in your browser and press Play. The player defaults to the full introduction and provides audio controls. For a local video player, open the MP4 directly. The separate interactive composition below covers the seven-second assembly shot.

The introduction includes a synthetic English voice reading the supplied brief, an instrumental score and a mechanical sound effect from Sound. The mix repeats the latch at different pitches and pauses the score for the central question. The studio sequence uses a 960 × 540 WebGL layer with typography at 1920 × 1080. The closing shot uses the simulation viewport from `outputs/film7500/49.mp4`, a V2-7500 recorded motor replay at 2× speed. The earlier installation is a conceptual illustration.

## Assembly study


This timing study compresses the first two beats of the introduction. One teal car rolls to rest in an ivory studio. A single camera orbits as the roof scanner, cameras, radar and finned computer approach their mounts. The layout is a conceptual illustration. No recorded driving or performance claims appear here.

## Review on this laptop

From the repository root run the following commands. The video dependencies are installed locally in this checkout. On another checkout run `npm ci` inside `video` first.

```bash
cd video
npm start
```

Open [the composition](http://127.0.0.1:4173/) in a WebGL 2 browser. Click Play or drag the timeline. Try [640 × 360](http://127.0.0.1:4173/?w=640) if playback skips frames. The MP4 preserves every frame independently of browser playback speed. Stop the server with Ctrl+C.

## Reproduce the preview

Node 18+, Python 3 for the local server, Chromium, and FFmpeg with libx264 are sufficient. No robotics packages are used. The renderer uses Fedora's installed Chromium. Set the CHROMIUM environment variable to another Chromium executable if needed. The studio uses the system Open Sans font when available.

```bash
npm run render
npm run render -- --clip
```

The first command replaces the three 1280 × 720 JPEGs at 1.00, 3.22 and 6.85 seconds. The second replaces the 960 × 540 H.264 MP4 at 30 fps. The renderer serves only project JavaScript and HTML to a local browser through Playwright routing. It uses software WebGL and sends frames directly to FFmpeg.

- `car.js` holds the original procedural body, wheels, sensor geometry, mount points and approach timing.
- `studio.js` controls studio reflections, soft projected contact shadows, orbit, typography and timeline. The labels track the projected component positions.
- `render.mjs` steps the same scene at fixed times. Three.js supplies the 3D renderer, with no React or Remotion runtime required.

## Rebuild locally

Run these commands from the video folder. Existing numbered frames are reused. The full build requires the local Sound stems, FFmpeg and the original simulation recording.

```bash
bash batch.sh 0 38.2
python3 mix.py
./finish.sh
node check-playback.mjs
```

The last part of the title hold and the simulation transition are assembled in FFmpeg. For audio changes alone, skip the first command. After regenerating the seven-second shot with the renderer, rerun `python3 mix.py` to restore its sound.
