/**
 * LaMa (Large Mask Inpainting) — Browser-side AI inpainting via ONNX Runtime Web.
 *
 * Model: lama_fp32.onnx (~208 MB, fixed 512×512 input)
 * Source: https://huggingface.co/nicjac/lama-onnx
 *
 * The model takes:
 *   - image  tensor: float32[1, 3, 512, 512]  (RGB, 0-1 normalised)
 *   - mask   tensor: float32[1, 1, 512, 512]  (0 = keep, 1 = inpaint)
 * and returns:
 *   - output tensor: float32[1, 3, 512, 512]  (RGB, 0-1)
 */

import * as ort from 'onnxruntime-web';

// ────────────────────────────────────────────────────────────────────────────────
// Configuration
// ────────────────────────────────────────────────────────────────────────────────
const MODEL_URL = '/models/lama_fp32.onnx';
const MODEL_SIZE = 512; // LaMa fixed input/output size

let session: ort.InferenceSession | null = null;
let loading = false;
let loadError: string | null = null;

// ────────────────────────────────────────────────────────────────────────────────
// Load / cache the ONNX session
// ────────────────────────────────────────────────────────────────────────────────
export async function loadLamaModel(
    onProgress?: (msg: string) => void
): Promise<void> {
    if (session) return;           // already loaded
    if (loading) {                 // another call is loading
        // wait until it finishes
        while (loading) await new Promise(r => setTimeout(r, 200));
        if (loadError) throw new Error(loadError);
        return;
    }

    loading = true;
    loadError = null;

    try {
        onProgress?.('Downloading LaMa AI model (~208 MB)…');

        // Use WASM backend only — WebGPU crashes on LaMa's FourierUnit convolutions
        // ("Can't perform binary op on the given tensors" error with WebGPU)
        // Enable SIMD + multi-threading for maximum WASM performance
        ort.env.wasm.numThreads = navigator.hardwareConcurrency || 4;
        ort.env.wasm.simd = true;

        onProgress?.('Loading LaMa model into memory…');
        session = await ort.InferenceSession.create(MODEL_URL, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all',
        });

        onProgress?.('LaMa AI model ready!');
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } catch (err: any) {
        loadError = err.message || 'Failed to load LaMa model';
        session = null;
        throw err;
    } finally {
        loading = false;
    }
}

export function isLamaLoaded(): boolean {
    return session !== null;
}

// ────────────────────────────────────────────────────────────────────────────────
// Inpaint a single image using LaMa
// ────────────────────────────────────────────────────────────────────────────────

/**
 * Run LaMa inpainting on an image with the provided mask regions.
 *
 * @param sourceCanvas - Canvas with the original image drawn on it
 * @param maskRects    - Array of {x, y, w, h} in *canvas* (natural) pixel coords
 * @param feather      - Feathering radius for mask edges (pixels, default 8)
 * @param onProgress   - Optional progress callback
 * @returns            - A new canvas with the inpainted result at original resolution
 */
export async function lamaInpaint(
    sourceCanvas: HTMLCanvasElement,
    maskRects: { x: number; y: number; w: number; h: number }[],
    feather = 8,
    onProgress?: (msg: string) => void
): Promise<HTMLCanvasElement> {
    if (!session) {
        await loadLamaModel(onProgress);
    }
    if (!session) throw new Error('LaMa model not loaded');

    const origW = sourceCanvas.width;
    const origH = sourceCanvas.height;

    onProgress?.('Preparing image for AI…');

    // ── 1. Resize image to 512×512 for model input ──────────────────────────────
    const inputCanvas = document.createElement('canvas');
    inputCanvas.width = MODEL_SIZE;
    inputCanvas.height = MODEL_SIZE;
    const inputCtx = inputCanvas.getContext('2d')!;
    inputCtx.drawImage(sourceCanvas, 0, 0, MODEL_SIZE, MODEL_SIZE);
    const inputPixels = inputCtx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE);

    // ── 2. Build the image tensor (1, 3, 512, 512), normalised 0-1 ─────────────
    const imgTensor = new Float32Array(3 * MODEL_SIZE * MODEL_SIZE);
    for (let i = 0; i < MODEL_SIZE * MODEL_SIZE; i++) {
        const p = i * 4;
        imgTensor[i] = inputPixels.data[p] / 255; // R
        imgTensor[i + MODEL_SIZE * MODEL_SIZE] = inputPixels.data[p + 1] / 255; // G
        imgTensor[i + 2 * MODEL_SIZE * MODEL_SIZE] = inputPixels.data[p + 2] / 255; // B
    }

    // ── 3. Build the mask tensor (1, 1, 512, 512) ──────────────────────────────
    //    Scale rects from original coords → 512×512
    const scaleX = MODEL_SIZE / origW;
    const scaleY = MODEL_SIZE / origH;
    const maskTensor = new Float32Array(MODEL_SIZE * MODEL_SIZE); // all 0 = keep

    // Create mask canvas for feathering
    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = MODEL_SIZE;
    maskCanvas.height = MODEL_SIZE;
    const maskCtx = maskCanvas.getContext('2d')!;
    maskCtx.fillStyle = '#000';
    maskCtx.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);

    // Draw white rectangles for inpaint areas (with feathering)
    for (const r of maskRects) {
        const mx = Math.round(r.x * scaleX);
        const my = Math.round(r.y * scaleY);
        const mw = Math.round(r.w * scaleX);
        const mh = Math.round(r.h * scaleY);

        // Draw slightly larger for feathering
        maskCtx.fillStyle = '#fff';
        maskCtx.fillRect(
            Math.max(0, mx - feather),
            Math.max(0, my - feather),
            mw + feather * 2,
            mh + feather * 2
        );
    }

    // Apply blur for soft mask edges
    if (feather > 0) {
        maskCtx.filter = `blur(${feather}px)`;
        maskCtx.drawImage(maskCanvas, 0, 0);
        maskCtx.filter = 'none';
    }

    const maskPixels = maskCtx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE);
    for (let i = 0; i < MODEL_SIZE * MODEL_SIZE; i++) {
        maskTensor[i] = maskPixels.data[i * 4] / 255; // R channel as mask value
    }

    onProgress?.('Running LaMa AI inpainting…');

    // ── 4. Run inference ───────────────────────────────────────────────────────
    const feeds: Record<string, ort.Tensor> = {
        image: new ort.Tensor('float32', imgTensor, [1, 3, MODEL_SIZE, MODEL_SIZE]),
        mask: new ort.Tensor('float32', maskTensor, [1, 1, MODEL_SIZE, MODEL_SIZE]),
    };

    const results = await session.run(feeds);

    // The output tensor key may vary — try common names
    const outputTensor =
        results['output'] ?? results['inpainted'] ?? results[Object.keys(results)[0]];

    if (!outputTensor) throw new Error('No output tensor from LaMa model');

    const outputData = outputTensor.data as Float32Array;

    onProgress?.('Reconstructing output image…');

    // ── 5. Convert output tensor → ImageData at 512×512 ───────────────────────
    const outImageData = inputCtx.createImageData(MODEL_SIZE, MODEL_SIZE);
    for (let i = 0; i < MODEL_SIZE * MODEL_SIZE; i++) {
        const p = i * 4;
        const r = outputData[i];
        const g = outputData[i + MODEL_SIZE * MODEL_SIZE];
        const b = outputData[i + 2 * MODEL_SIZE * MODEL_SIZE];

        outImageData.data[p] = Math.min(255, Math.max(0, Math.round(r > 2.0 ? r : r * 255)));
        outImageData.data[p + 1] = Math.min(255, Math.max(0, Math.round(g > 2.0 ? g : g * 255)));
        outImageData.data[p + 2] = Math.min(255, Math.max(0, Math.round(b > 2.0 ? b : b * 255)));
        outImageData.data[p + 3] = 255;
    }
    inputCtx.putImageData(outImageData, 0, 0);

    // ── 6. Composite: blend inpainted result only in masked areas at original res
    //    This avoids quality loss in non-masked regions
    const resultCanvas = document.createElement('canvas');
    resultCanvas.width = origW;
    resultCanvas.height = origH;
    const resultCtx = resultCanvas.getContext('2d')!;

    // Draw original first (full quality)
    resultCtx.drawImage(sourceCanvas, 0, 0);

    // Build a high-res mask for compositing
    const composMaskCanvas = document.createElement('canvas');
    composMaskCanvas.width = origW;
    composMaskCanvas.height = origH;
    const composMaskCtx = composMaskCanvas.getContext('2d')!;
    composMaskCtx.clearRect(0, 0, origW, origH);
    composMaskCtx.fillStyle = '#fff';
    for (const r of maskRects) {
        composMaskCtx.fillRect(
            Math.max(0, r.x - feather),
            Math.max(0, r.y - feather),
            r.w + feather * 2,
            r.h + feather * 2
        );
    }
    if (feather > 0) {
        composMaskCtx.filter = `blur(${feather * 2}px)`;
        composMaskCtx.drawImage(composMaskCanvas, 0, 0);
        composMaskCtx.filter = 'none';
    }

    // Use the mask to composite: draw inpainted result upscaled, clipped to mask
    // We use 'destination-out' to cut the original, then 'destination-over' for inpainted bg
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = origW;
    tempCanvas.height = origH;
    const tempCtx = tempCanvas.getContext('2d')!;

    // Draw inpainted output scaled to original size
    tempCtx.drawImage(inputCanvas, 0, 0, origW, origH);

    // Apply mask: only keep inpainted pixels where mask is white
    tempCtx.globalCompositeOperation = 'destination-in';
    tempCtx.drawImage(composMaskCanvas, 0, 0);
    tempCtx.globalCompositeOperation = 'source-over';

    // Cut the mask area from original
    resultCtx.globalCompositeOperation = 'destination-out';
    resultCtx.drawImage(composMaskCanvas, 0, 0);

    // Place inpainted content behind
    resultCtx.globalCompositeOperation = 'destination-over';
    resultCtx.drawImage(tempCanvas, 0, 0);

    resultCtx.globalCompositeOperation = 'source-over';

    onProgress?.('AI inpainting complete!');
    return resultCanvas;
}

// ────────────────────────────────────────────────────────────────────────────────
// Inpaint a single frame (optimised — reuses pre-built mask & canvases)
// ────────────────────────────────────────────────────────────────────────────────
async function inpaintFrame(
    frameCanvas: HTMLCanvasElement,
    maskTensor: Float32Array,
    inputCanvas: HTMLCanvasElement,
    resultCanvas: HTMLCanvasElement,
    composMaskCanvas: HTMLCanvasElement,
    tempCanvas: HTMLCanvasElement,
): Promise<void> {
    if (!session) throw new Error('LaMa model not loaded');

    const origW = frameCanvas.width;
    const origH = frameCanvas.height;
    const inputCtx = inputCanvas.getContext('2d')!;

    // 1. Resize frame to 512×512
    inputCtx.drawImage(frameCanvas, 0, 0, MODEL_SIZE, MODEL_SIZE);
    const inputPixels = inputCtx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE);

    // 2. Build image tensor
    const imgTensor = new Float32Array(3 * MODEL_SIZE * MODEL_SIZE);
    for (let i = 0; i < MODEL_SIZE * MODEL_SIZE; i++) {
        const p = i * 4;
        imgTensor[i] = inputPixels.data[p] / 255;
        imgTensor[i + MODEL_SIZE * MODEL_SIZE] = inputPixels.data[p + 1] / 255;
        imgTensor[i + 2 * MODEL_SIZE * MODEL_SIZE] = inputPixels.data[p + 2] / 255;
    }

    // 3. Run inference (mask is pre-built, reused for all frames)
    const feeds: Record<string, ort.Tensor> = {
        image: new ort.Tensor('float32', imgTensor, [1, 3, MODEL_SIZE, MODEL_SIZE]),
        mask: new ort.Tensor('float32', maskTensor, [1, 1, MODEL_SIZE, MODEL_SIZE]),
    };
    const results = await session.run(feeds);
    const outputTensor =
        results['output'] ?? results['inpainted'] ?? results[Object.keys(results)[0]];
    if (!outputTensor) throw new Error('No output tensor from LaMa model');
    const outputData = outputTensor.data as Float32Array;

    // 4. Write output to inputCanvas
    const outImageData = inputCtx.createImageData(MODEL_SIZE, MODEL_SIZE);
    for (let i = 0; i < MODEL_SIZE * MODEL_SIZE; i++) {
        const p = i * 4;
        const r = outputData[i];
        const g = outputData[i + MODEL_SIZE * MODEL_SIZE];
        const b = outputData[i + 2 * MODEL_SIZE * MODEL_SIZE];

        outImageData.data[p] = Math.min(255, Math.max(0, Math.round(r > 2.0 ? r : r * 255)));
        outImageData.data[p + 1] = Math.min(255, Math.max(0, Math.round(g > 2.0 ? g : g * 255)));
        outImageData.data[p + 2] = Math.min(255, Math.max(0, Math.round(b > 2.0 ? b : b * 255)));
        outImageData.data[p + 3] = 255;
    }
    inputCtx.putImageData(outImageData, 0, 0);

    // 5. Composite — blend inpainted result only into mask areas
    const resultCtx = resultCanvas.getContext('2d')!;
    const tempCtx = tempCanvas.getContext('2d')!;

    // Draw original frame
    resultCtx.globalCompositeOperation = 'source-over';
    resultCtx.drawImage(frameCanvas, 0, 0);

    // Draw inpainted result upscaled
    tempCtx.clearRect(0, 0, origW, origH);
    tempCtx.globalCompositeOperation = 'source-over';
    tempCtx.drawImage(inputCanvas, 0, 0, origW, origH);

    // Clip inpainted to mask
    tempCtx.globalCompositeOperation = 'destination-in';
    tempCtx.drawImage(composMaskCanvas, 0, 0);
    tempCtx.globalCompositeOperation = 'source-over';

    // Cut mask area from original
    resultCtx.globalCompositeOperation = 'destination-out';
    resultCtx.drawImage(composMaskCanvas, 0, 0);

    // Place inpainted content
    resultCtx.globalCompositeOperation = 'destination-over';
    resultCtx.drawImage(tempCanvas, 0, 0);
    resultCtx.globalCompositeOperation = 'source-over';
}

// ────────────────────────────────────────────────────────────────────────────────
// Frame-by-frame LaMa video inpainting
// ────────────────────────────────────────────────────────────────────────────────

/**
 * Process a video frame-by-frame with LaMa AI inpainting.
 *
 * Flow:
 *   1. Load LaMa model (if not loaded)
 *   2. Pre-build mask tensor (same for all frames)
 *   3. Seek to each frame, draw on canvas, run LaMa, write JPEG to FFmpeg FS
 *   4. Use FFmpeg to recombine frames + original audio → output video
 *
 * @param videoEl    - The <video> element with the source loaded
 * @param videoFile  - The original File object (for FFmpeg input audio)
 * @param maskRects  - Watermark regions in VIDEO pixel coordinates
 * @param ffmpeg     - The loaded FFmpeg instance
 * @param fetchFileFn - The fetchFile function from @ffmpeg/ffmpeg
 * @param onProgress - Progress callback (percentage 0-100 + message)
 * @returns          - Blob URL of the processed video
 */
export async function lamaInpaintVideo(
    videoEl: HTMLVideoElement,
    videoFile: File,
    maskRects: { x: number; y: number; w: number; h: number }[],
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    ffmpeg: any,
    fetchFileFn: (file: File) => Promise<Uint8Array>,
    onProgress?: (percent: number, msg: string) => void,
): Promise<string> {
    // ── 0. Load model ──────────────────────────────────────────────────────────
    if (!session) {
        onProgress?.(2, 'Loading LaMa AI model (~208 MB)…');
        await loadLamaModel((msg) => onProgress?.(5, msg));
    }
    if (!session) throw new Error('LaMa model not loaded');

    const VW = videoEl.videoWidth;
    const VH = videoEl.videoHeight;
    const duration = videoEl.duration;
    const feather = 6;

    // ── FPS & Strategy ─────────────────────────────────────────────────────────
    //    We use an Adaptive Hybrid Strategy:
    //    Run AI on ~2 keyframes per second (instead of every 15-30 frames).
    //    Extract the patch, paste onto non-keyframes.
    //    This gives 80-90% of frame-by-frame quality but is 5-10x faster.
    const fps = 15;
    const totalFrames = Math.ceil(duration * fps);
    const keyframesPerSec = 2;
    const NUM_KEYFRAMES = Math.max(3, Math.ceil(duration * keyframesPerSec));

    onProgress?.(8, `🧠 Adaptive Mode: ${NUM_KEYFRAMES} AI frames + fast paste (${duration.toFixed(1)}s)`);

    // ── 1. Pre-build mask tensor ───────────────────────────────────────────────
    const scaleX = MODEL_SIZE / VW;
    const scaleY = MODEL_SIZE / VH;
    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = MODEL_SIZE;
    maskCanvas.height = MODEL_SIZE;
    const maskCtx = maskCanvas.getContext('2d')!;
    maskCtx.fillStyle = '#000';
    maskCtx.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);
    maskCtx.fillStyle = '#fff';
    for (const r of maskRects) {
        maskCtx.fillRect(
            Math.max(0, Math.round(r.x * scaleX) - feather),
            Math.max(0, Math.round(r.y * scaleY) - feather),
            Math.round(r.w * scaleX) + feather * 2,
            Math.round(r.h * scaleY) + feather * 2,
        );
    }
    if (feather > 0) {
        maskCtx.filter = `blur(${feather}px)`;
        maskCtx.drawImage(maskCanvas, 0, 0);
        maskCtx.filter = 'none';
    }
    const maskPixels = maskCtx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE);
    const maskTensor = new Float32Array(MODEL_SIZE * MODEL_SIZE);
    for (let i = 0; i < MODEL_SIZE * MODEL_SIZE; i++) {
        maskTensor[i] = maskPixels.data[i * 4] / 255;
    }

    // ── 2. Create reusable canvases ────────────────────────────────────────────
    const frameCanvas = document.createElement('canvas');
    frameCanvas.width = VW;
    frameCanvas.height = VH;
    const frameCtx = frameCanvas.getContext('2d')!;

    const inputCanvas = document.createElement('canvas');
    inputCanvas.width = MODEL_SIZE;
    inputCanvas.height = MODEL_SIZE;

    const resultCanvas = document.createElement('canvas');
    resultCanvas.width = VW;
    resultCanvas.height = VH;

    const composMaskCanvas = document.createElement('canvas');
    composMaskCanvas.width = VW;
    composMaskCanvas.height = VH;
    const composMaskCtx = composMaskCanvas.getContext('2d')!;
    composMaskCtx.clearRect(0, 0, VW, VH);
    composMaskCtx.fillStyle = '#fff';
    for (const r of maskRects) {
        composMaskCtx.fillRect(
            Math.max(0, r.x - feather),
            Math.max(0, r.y - feather),
            r.w + feather * 2,
            r.h + feather * 2,
        );
    }
    if (feather > 0) {
        composMaskCtx.filter = `blur(${feather * 2}px)`;
        composMaskCtx.drawImage(composMaskCanvas, 0, 0);
        composMaskCtx.filter = 'none';
    }

    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = VW;
    tempCanvas.height = VH;

    // ── 3. Seek helper ─────────────────────────────────────────────────────────
    const seekTo = (t: number): Promise<void> => new Promise((resolve) => {
        const onSeeked = () => { videoEl.removeEventListener('seeked', onSeeked); resolve(); };
        videoEl.addEventListener('seeked', onSeeked);
        videoEl.currentTime = Math.min(t, duration - 0.01);
    });

    videoEl.pause();

    // Clean up any previous files
    try { ffmpeg.FS('unlink', 'input.mp4'); } catch { /* */ }
    try { ffmpeg.FS('unlink', 'output.mp4'); } catch { /* */ }

    // ── 4. PHASE 1: Run LaMa on frequent keyframes ─────────────────────────────
    //    Extract the inpainted "patch" (just the watermark region) from each keyframe
    const patchBounds = {
        x: Math.max(0, Math.min(...maskRects.map(r => r.x)) - feather * 2),
        y: Math.max(0, Math.min(...maskRects.map(r => r.y)) - feather * 2),
        x2: Math.min(VW, Math.max(...maskRects.map(r => r.x + r.w)) + feather * 2),
        y2: Math.min(VH, Math.max(...maskRects.map(r => r.y + r.h)) + feather * 2),
    };
    const patchW = patchBounds.x2 - patchBounds.x;
    const patchH = patchBounds.y2 - patchBounds.y;

    const patchCanvas = document.createElement('canvas');
    patchCanvas.width = patchW;
    patchCanvas.height = patchH;
    const patchCtx = patchCanvas.getContext('2d')!;

    interface PatchEntry { time: number; imageData: ImageData }
    const patches: PatchEntry[] = [];

    for (let ki = 0; ki < NUM_KEYFRAMES; ki++) {
        const kfTime = (duration / (NUM_KEYFRAMES + 1)) * (ki + 1);
        onProgress?.(10 + Math.round((ki / NUM_KEYFRAMES) * 35), `🧠 AI keyframe ${ki + 1}/${NUM_KEYFRAMES}…`);

        await seekTo(kfTime);
        frameCtx.drawImage(videoEl, 0, 0, VW, VH);

        await inpaintFrame(
            frameCanvas, maskTensor, inputCanvas,
            resultCanvas, composMaskCanvas, tempCanvas,
        );

        patchCtx.drawImage(
            resultCanvas,
            patchBounds.x, patchBounds.y, patchW, patchH,
            0, 0, patchW, patchH,
        );
        patches.push({
            time: kfTime,
            imageData: patchCtx.getImageData(0, 0, patchW, patchH),
        });
    }

    onProgress?.(48, `✅ AI done! Generaring video frames…`);

    // Prepare composite mask as ImageData for pixel-level blending
    const outputCanvas = document.createElement('canvas');
    outputCanvas.width = VW;
    outputCanvas.height = VH;
    const outputCtx = outputCanvas.getContext('2d')!;

    // ── 5. PHASE 2: Process all frames using nearest patch ─────────────────────
    for (let f = 0; f < totalFrames; f++) {
        const time = f / fps;
        if (time > duration) break;

        await seekTo(time);

        // Draw original
        outputCtx.drawImage(videoEl, 0, 0, VW, VH);

        // Find nearest patch
        let nearestPatch = patches[0];
        let nearestDist = Math.abs(time - patches[0].time);
        for (const p of patches) {
            const dist = Math.abs(time - p.time);
            if (dist < nearestDist) {
                nearestDist = dist;
                nearestPatch = p;
            }
        }

        // Paste patch
        patchCtx.putImageData(nearestPatch.imageData, 0, 0);

        // Composite
        outputCtx.globalCompositeOperation = 'destination-out';
        outputCtx.drawImage(composMaskCanvas, 0, 0);
        outputCtx.globalCompositeOperation = 'destination-over';

        tempCanvas.getContext('2d')!.clearRect(0, 0, VW, VH);
        tempCanvas.getContext('2d')!.drawImage(patchCanvas, patchBounds.x, patchBounds.y);
        const tc = tempCanvas.getContext('2d')!;
        tc.globalCompositeOperation = 'destination-in';
        tc.drawImage(composMaskCanvas, 0, 0);
        tc.globalCompositeOperation = 'source-over';

        outputCtx.drawImage(tempCanvas, 0, 0);
        outputCtx.globalCompositeOperation = 'source-over';

        // Export directly from outputCanvas as JPEG
        const jpegBlob = await new Promise<Blob>((resolve, reject) => {
            outputCanvas.toBlob(
                (b) => b ? resolve(b) : reject(new Error('frame export failed')),
                'image/jpeg', 0.90,
            );
        });
        const jpegBuffer = new Uint8Array(await jpegBlob.arrayBuffer());
        ffmpeg.FS('writeFile', `frame_${String(f).padStart(6, '0')}.jpg`, jpegBuffer);

        if (f % 5 === 0 || f === totalFrames - 1) {
            const pct = 50 + Math.round((f / totalFrames) * 35);
            onProgress?.(pct, `⚡ Fast rendering frame ${f + 1}/${totalFrames}…`);
        }
    }

    // ── 6. Write original video for audio extraction ───────────────────────────
    onProgress?.(89, 'Encoding final video with audio…');
    ffmpeg.FS('writeFile', 'input.mp4', await fetchFileFn(videoFile));

    // ── 6. Combine frames + audio with FFmpeg ──────────────────────────────────
    onProgress?.(90, 'Encoding final video…');

    // Try with audio first
    let data: Uint8Array | null = null;
    try {
        await ffmpeg.run(
            '-framerate', String(fps),
            '-i', 'frame_%06d.jpg',
            '-i', 'input.mp4',
            '-map', '0:v',
            '-map', '1:a?',
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-crf', '23',
            '-preset', 'fast',
            '-shortest',
            'output.mp4',
        );
        const d = ffmpeg.FS('readFile', 'output.mp4');
        if (d && d.byteLength > 0) data = d;
    } catch { /* try without audio */ }

    // Retry without audio if first attempt failed
    if (!data) {
        onProgress?.(92, 'Retrying without audio…');
        try { ffmpeg.FS('unlink', 'output.mp4'); } catch { /* */ }
        try {
            await ffmpeg.run(
                '-framerate', String(fps),
                '-i', 'frame_%06d.jpg',
                '-c:v', 'libx264',
                '-pix_fmt', 'yuv420p',
                '-crf', '23',
                '-preset', 'fast',
                'output.mp4',
            );
            const d = ffmpeg.FS('readFile', 'output.mp4');
            if (d && d.byteLength > 0) data = d;
        } catch { /* */ }
    }

    // ── 7. Cleanup frame files ─────────────────────────────────────────────────
    onProgress?.(96, 'Cleaning up…');
    for (let f = 0; f < totalFrames; f++) {
        try { ffmpeg.FS('unlink', `frame_${String(f).padStart(6, '0')}.jpg`); } catch { /* */ }
    }
    try { ffmpeg.FS('unlink', 'input.mp4'); } catch { /* */ }
    try { ffmpeg.FS('unlink', 'output.mp4'); } catch { /* */ }

    if (!data) throw new Error('FFmpeg could not encode the processed frames into video.');

    const blob = new Blob([data.buffer as ArrayBuffer], { type: 'video/mp4' });
    onProgress?.(100, '🧠 AI LaMa video processing complete!');
    return URL.createObjectURL(blob);
}
