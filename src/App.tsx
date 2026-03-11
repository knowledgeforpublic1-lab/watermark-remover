import { useState, useRef, useEffect, useCallback } from 'react';
import type { MouseEvent, TouchEvent, DragEvent } from 'react';
import { createFFmpeg, fetchFile } from '@ffmpeg/ffmpeg';
import {
  UploadCloud, Eraser, Download, Anchor, Play, Pause,
  RotateCcw, Trash2, Info, CheckCircle2, XCircle,
  SlidersHorizontal, ZoomIn, Scissors, Search, Image as ImageIcon
} from 'lucide-react';
import { lamaInpaint, lamaInpaintVideo } from './lama-inpainter';
import './index.css';

// ─── Types ────────────────────────────────────────────────────────────────────
interface Rect { x: number; y: number; w: number; h: number }
interface Toast { id: number; type: 'success' | 'error' | 'info'; message: string }
type CoverMode = 'lama' | 'blend' | 'blur' | 'color';
type UpscaleMode = 'none' | '1080p' | '4k' | '2x';
type MediaType = 'video' | 'image';

// ─── Logo-Based Template Matching ─────────────────────────────────────────────
// User uploads watermark logo → we find it in video frames via template matching
async function matchLogoInVideo(
  video: HTMLVideoElement,
  logoImg: HTMLImageElement,
  displayW: number,
  displayH: number
): Promise<Rect | null> {
  const VW = video.videoWidth;
  const VH = video.videoHeight;
  const dur = video.duration;
  if (!VW || !VH || !dur || dur < 0.3) return null;

  // Scale down for faster matching
  const SCALE = Math.min(1, 640 / VW);
  const sw = Math.round(VW * SCALE);
  const sh = Math.round(VH * SCALE);

  // Scale logo proportionally
  const logoScaleX = sw / VW;
  const logoScaleY = sh / VH;
  const lw = Math.max(8, Math.round(logoImg.naturalWidth * logoScaleX));
  const lh = Math.max(8, Math.round(logoImg.naturalHeight * logoScaleY));
  if (lw >= sw || lh >= sh) return null;

  // Draw logo to get pixel data
  const logoCanvas = document.createElement('canvas');
  logoCanvas.width = lw; logoCanvas.height = lh;
  const logoCtx = logoCanvas.getContext('2d', { willReadFrequently: true })!;
  logoCtx.drawImage(logoImg, 0, 0, lw, lh);
  const logoData = logoCtx.getImageData(0, 0, lw, lh).data;
  const logoGray = new Float32Array(lw * lh);
  for (let i = 0; i < lw * lh; i++) {
    const p = i * 4;
    logoGray[i] = logoData[p] * 0.299 + logoData[p + 1] * 0.587 + logoData[p + 2] * 0.114;
  }

  const frameCanvas = document.createElement('canvas');
  frameCanvas.width = sw; frameCanvas.height = sh;
  const frameCtx = frameCanvas.getContext('2d', { willReadFrequently: true })!;

  const wasPlaying = !video.paused;
  video.pause();
  const origTime = video.currentTime;
  const seekTo = (t: number) => new Promise<void>((res) => {
    const h = () => { video.removeEventListener('seeked', h); res(); };
    video.addEventListener('seeked', h);
    video.currentTime = Math.max(0.05, Math.min(t, dur - 0.05));
  });

  let bestMatch = { x: 0, y: 0, score: Infinity };
  const STEP = 3;

  for (let fi = 0; fi < 5; fi++) {
    await seekTo((dur / 6) * (fi + 1));
    frameCtx.drawImage(video, 0, 0, sw, sh);
    const fd = frameCtx.getImageData(0, 0, sw, sh).data;
    const fg = new Float32Array(sw * sh);
    for (let i = 0; i < sw * sh; i++) {
      const p = i * 4;
      fg[i] = fd[p] * 0.299 + fd[p + 1] * 0.587 + fd[p + 2] * 0.114;
    }

    for (let ty = 0; ty <= sh - lh; ty += STEP) {
      for (let tx = 0; tx <= sw - lw; tx += STEP) {
        let sad = 0, n = 0;
        for (let ly = 0; ly < lh; ly += 2) {
          for (let lx = 0; lx < lw; lx += 2) {
            sad += Math.abs(fg[(ty + ly) * sw + (tx + lx)] - logoGray[ly * lw + lx]);
            n++;
          }
        }
        const avg = sad / n;
        if (avg < bestMatch.score) bestMatch = { x: tx, y: ty, score: avg };
      }
    }
  }

  await seekTo(origTime);
  if (wasPlaying) video.play();

  console.log(`[TemplateMatch] best=${bestMatch.score.toFixed(1)} at (${bestMatch.x},${bestMatch.y})`);
  if (bestMatch.score > 80) return null;

  const dsx = displayW / sw, dsy = displayH / sh;

  // Add padding so the bounding box covers soft edges and shadows of the watermark
  const padW = Math.round((lw * dsx) * 0.1); // 10% width padding
  const padH = Math.round((lh * dsy) * 0.1); // 10% height padding

  return {
    x: Math.max(0, Math.round(bestMatch.x * dsx) - padW),
    y: Math.max(0, Math.round(bestMatch.y * dsy) - padH),
    w: Math.round(lw * dsx) + padW * 2,
    h: Math.round(lh * dsy) + padH * 2,
  };
}

// ─── Toast ────────────────────────────────────────────────────────────────────
function ToastContainer({ toasts, onRemove }: { toasts: Toast[]; onRemove: (id: number) => void }) {
  return (
    <div className="toast-container">
      {toasts.map(t => (
        <div key={t.id} className={`toast toast-${t.type}`}>
          {t.type === 'success' && <CheckCircle2 size={16} />}
          {t.type === 'error' && <XCircle size={16} />}
          {t.type === 'info' && <Info size={16} />}
          <span>{t.message}</span>
          <button onClick={() => onRemove(t.id)} className="toast-close">×</button>
        </div>
      ))}
    </div>
  );
}

// ─── Video Controls ───────────────────────────────────────────────────────────
function VideoControls({ videoRef }: { videoRef: React.RefObject<HTMLVideoElement | null> }) {
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    const onTime = () => setCurrentTime(v.currentTime);
    const onMeta = () => setDuration(v.duration);
    const onPlay = () => setPlaying(true);
    const onPause = () => setPlaying(false);
    v.addEventListener('timeupdate', onTime);
    v.addEventListener('loadedmetadata', onMeta);
    v.addEventListener('play', onPlay);
    v.addEventListener('pause', onPause);
    return () => {
      v.removeEventListener('timeupdate', onTime);
      v.removeEventListener('loadedmetadata', onMeta);
      v.removeEventListener('play', onPlay);
      v.removeEventListener('pause', onPause);
    };
  }, [videoRef]);

  const fmt = (s: number) => `${Math.floor(s / 60)}:${Math.floor(s % 60).toString().padStart(2, '0')}`;
  const toggle = () => { const v = videoRef.current; if (!v) return; if (playing) v.pause(); else v.play(); };

  return (
    <div className="video-controls">
      <button className="ctrl-btn" onClick={toggle}>{playing ? <Pause size={16} /> : <Play size={16} />}</button>
      <span className="ctrl-time">{fmt(currentTime)}</span>
      <input type="range" min={0} max={duration || 1} step={0.01} value={currentTime}
        className="ctrl-seek"
        onChange={e => {
          const v = videoRef.current;
          if (v) { v.currentTime = +e.target.value; setCurrentTime(+e.target.value); }
        }} />
      <span className="ctrl-time">{fmt(duration)}</span>
    </div>
  );
}

// ─── App ──────────────────────────────────────────────────────────────────────
function App() {
  const [mediaType, setMediaType] = useState<MediaType>('video');
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState('');
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imageUrl, setImageUrl] = useState('');
  const [processedUrl, setProcessedUrl] = useState('');
  const [status, setStatus] = useState('idle');
  const [progress, setProgress] = useState(0);
  const [errorMsg, setErrorMsg] = useState('');

  const [isDrawing, setIsDrawing] = useState(false);
  const [startPos, setStartPos] = useState({ x: 0, y: 0 });
  const [rects, setRects] = useState<Rect[]>([]);
  const [currentRect, setCurrentRect] = useState<Rect | null>(null);

  const [coverMode, setCoverMode] = useState<CoverMode>('lama');
  const [lamaStatus, setLamaStatus] = useState('');
  const [upscaleMode, setUpscaleMode] = useState<UpscaleMode>('none');
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [showComparison, setShowComparison] = useState(false);
  const [videoInfo, setVideoInfo] = useState<{ w: number; h: number; size: string } | null>(null);
  const [detectMsg, setDetectMsg] = useState('');

  // Logo-based detection
  const [logoFile, setLogoFile] = useState<File | null>(null);
  const [logoUrl, setLogoUrl] = useState('');
  const logoImgRef = useRef<HTMLImageElement | null>(null);

  const toastId = useRef(0);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const ffmpegRef = useRef<any>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const detectedRef = useRef(false);

  const hasFile = videoFile || imageFile;

  const addToast = useCallback((type: Toast['type'], message: string) => {
    const id = ++toastId.current;
    setToasts(prev => [...prev, { id, type, message }]);
    setTimeout(() => setToasts(prev => prev.filter(t => t.id !== id)), 4500);
  }, []);
  const removeToast = useCallback((id: number) => setToasts(prev => prev.filter(t => t.id !== id)), []);

  // Load FFmpeg
  useEffect(() => {
    if (!ffmpegRef.current) ffmpegRef.current = createFFmpeg({ log: true });
    (async () => {
      setStatus('loading-ffmpeg');
      try {
        const ff = ffmpegRef.current;
        ff.setProgress(({ ratio }: { ratio: number }) => setProgress(Math.max(0, ratio * 100)));
        if (!ff.isLoaded()) await ff.load();
        setStatus('idle');
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } catch (e: any) {
        setStatus('error');
        setErrorMsg(e.message);
        addToast('error', 'AI engine failed to load. Try refreshing.');
      }
    })();
  }, [addToast]);

  // Keyboard shortcuts
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.key === 'z') setRects(p => p.slice(0, -1));
      if (e.key === 'Escape') { setIsDrawing(false); setCurrentRect(null); }
    };
    window.addEventListener('keydown', h);
    return () => window.removeEventListener('keydown', h);
  }, []);

  const loadFile = (file: File) => {
    const isVideo = file.type.startsWith('video/');
    const isImage = file.type.startsWith('image/');
    if (!isVideo && !isImage) { addToast('error', 'Please upload a video or image file!'); return; }
    if (file.size > 500 * 1024 * 1024) { addToast('error', 'File too large! Max 500 MB.'); return; }
    detectedRef.current = false;
    setProcessedUrl('');
    setRects([]);
    setCurrentRect(null);
    setErrorMsg('');
    setVideoInfo(null);
    setShowComparison(false);
    setDetectMsg('');
    if (isImage) {
      setMediaType('image');
      setImageFile(file);
      setImageUrl(URL.createObjectURL(file));
      setVideoFile(null);
      setVideoUrl('');
    } else {
      setMediaType('video');
      setVideoFile(file);
      setVideoUrl(URL.createObjectURL(file));
      setImageFile(null);
      setImageUrl('');
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0]; if (f) loadFile(f);
  };

  const handleDragOver = (e: DragEvent<HTMLLabelElement>) => { e.preventDefault(); setIsDraggingFile(true); };
  const handleDragLeave = (e: DragEvent<HTMLLabelElement>) => { e.preventDefault(); setIsDraggingFile(false); };
  const handleDrop = (e: DragEvent<HTMLLabelElement>) => {
    e.preventDefault(); setIsDraggingFile(false);
    const f = e.dataTransfer.files?.[0]; if (f) loadFile(f);
  };

  // Paste support
  useEffect(() => {
    const handlePaste = (e: ClipboardEvent) => {
      if (document.activeElement?.tagName === 'INPUT' || document.activeElement?.tagName === 'TEXTAREA') return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) {
            loadFile(file);
            addToast('success', 'Image pasted from clipboard!');
            break;
          }
        }
      }
    };
    window.addEventListener('paste', handlePaste);
    return () => window.removeEventListener('paste', handlePaste);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Video ready — just show info, no auto-detect
  const handleVideoReady = () => {
    const v = videoRef.current;
    if (!v || detectedRef.current) return;
    detectedRef.current = true;
    setVideoInfo({ w: v.videoWidth, h: v.videoHeight, size: ((videoFile?.size ?? 0) / 1024 / 1024).toFixed(1) });
    if (!logoFile) {
      setDetectMsg('📌 Upload watermark logo to auto-find it, or draw manually on the video.');
    }
  };

  const handleImageReady = () => {
    const img = imageRef.current;
    if (!img || detectedRef.current) return;
    detectedRef.current = true;
    setVideoInfo({ w: img.naturalWidth, h: img.naturalHeight, size: ((imageFile?.size ?? 0) / 1024 / 1024).toFixed(1) });
    setDetectMsg('📌 Draw on the watermark area to select it, then click Remove.');
  };

  // Handle logo image upload
  const handleLogoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f || !f.type.startsWith('image/')) { addToast('error', 'Please upload an image file!'); return; }
    setLogoFile(f);
    const url = URL.createObjectURL(f);
    setLogoUrl(url);
    // Preload image
    const img = new Image();
    img.onload = () => {
      logoImgRef.current = img;
      addToast('success', 'Watermark logo loaded! Click "Find & Mark" to scan.');
      setDetectMsg('✅ Logo uploaded. Click "Find & Mark" to scan video.');
    };
    img.src = url;
  };

  // Scan video for uploaded logo
  const scanForLogo = async () => {
    const v = videoRef.current;
    const logo = logoImgRef.current;
    if (!v || !logo || status === 'processing' || status === 'detecting') return;
    setRects([]);
    setDetectMsg('🔍 Scanning video for watermark logo...');
    setStatus('detecting');
    try {
      const cw = v.clientWidth || v.videoWidth;
      const ch = v.clientHeight || v.videoHeight;
      const match = await matchLogoInVideo(v, logo, cw, ch);
      if (match) {
        setRects([match]);
        setDetectMsg('✅ Watermark found! Adjust if needed & click Remove.');
        addToast('success', 'Watermark logo found in video!');
      } else {
        setDetectMsg('⚠️ Logo not found. Try a clearer logo image, or draw manually.');
        addToast('info', 'Logo not found. Draw manually.');
      }
    } catch {
      setDetectMsg('⚠️ Scan failed. Draw manually on the watermark.');
    }
    setStatus('idle');
  };

  // Drawing helpers
  const getPos = (e: MouseEvent<HTMLDivElement> | TouchEvent<HTMLDivElement>, el: HTMLDivElement) => {
    const { left, top } = el.getBoundingClientRect();
    if ('touches' in e) return { x: e.touches[0].clientX - left, y: e.touches[0].clientY - top };
    return { x: (e as MouseEvent).clientX - left, y: (e as MouseEvent).clientY - top };
  };

  const startDrawing = (e: MouseEvent<HTMLDivElement> | TouchEvent<HTMLDivElement>) => {
    if (status === 'processing' || status === 'detecting') return;
    if ((e.target as HTMLElement).tagName === 'BUTTON') return;
    const pos = getPos(e, e.currentTarget);
    setIsDrawing(true); setStartPos(pos); setCurrentRect({ x: pos.x, y: pos.y, w: 0, h: 0 });
  };

  const draw = (e: MouseEvent<HTMLDivElement> | TouchEvent<HTMLDivElement>) => {
    if (!isDrawing) return;
    if ('touches' in e) e.preventDefault();
    const pos = getPos(e, e.currentTarget);
    setCurrentRect({
      x: Math.min(startPos.x, pos.x), y: Math.min(startPos.y, pos.y),
      w: Math.abs(pos.x - startPos.x), h: Math.abs(pos.y - startPos.y),
    });
  };

  const endDrawing = () => {
    if (isDrawing && currentRect && currentRect.w > 5 && currentRect.h > 5)
      setRects(prev => [...prev, currentRect]);
    setIsDrawing(false); setCurrentRect(null);
  };

  // ─── Process video with FFmpeg ──────────────────────────────────────────────
  const processVideo = async () => {
    if (rects.length === 0 || !videoFile || !videoRef.current) return;
    setStatus('processing'); setProgress(0); setErrorMsg('');
    const ff = ffmpegRef.current;
    const vid = videoRef.current;
    const VW = vid.videoWidth, VH = vid.videoHeight;
    const sx = VW / vid.clientWidth, sy = VH / vid.clientHeight;

    try {
      // Map display coords → video coords (ensure even values and 1px border for delogo)
      const mapped = rects.map(r => {
        let x = Math.max(1, Math.round(r.x * sx));
        let y = Math.max(1, Math.round(r.y * sy));
        let w = Math.max(4, Math.round(r.w * sx));
        let h = Math.max(4, Math.round(r.h * sy));
        
        // delogo needs surrounding pixels, so x+w cannot reach VW exactly
        if (x + w >= VW - 1) w = VW - x - 2;
        if (y + h >= VH - 1) h = VH - y - 2;
        
        x -= x % 2; y -= y % 2;
        w -= w % 2; h -= h % 2;
        
        // Final safety max
        x = Math.max(1, x);
        y = Math.max(1, y);
        if (w < 4) w = 4;
        if (h < 4) h = 4;
        return { x, y, w, h };
      });

      // ── LaMa AI frame-by-frame mode ───────────────────────────────────────
      if (coverMode === 'lama') {
        setLamaStatus('🧠 Starting AI frame-by-frame processing…');
        addToast('info', 'LaMa AI will process every frame — this takes time but gives the best quality!');

        const resultUrl = await lamaInpaintVideo(
          vid,
          videoFile,
          mapped,
          ff,
          fetchFile,
          (pct, msg) => {
            setProgress(pct);
            setLamaStatus(msg);
          },
        );

        setProcessedUrl(resultUrl);
        setStatus('success');
        setLamaStatus('');
        addToast('success', '🧠 AI LaMa video processing complete — best quality!');
        return;
      }

      // ── Other modes: blend (delogo), blur, color ──────────────────────────
      // Helper: build upscale suffix
      const getScale = () => {
        if (upscaleMode === '1080p') return ',scale=-2:1080';
        if (upscaleMode === '4k') return ',scale=-2:2160';
        if (upscaleMode === '2x') return ',scale=iw*2:ih*2';
        return '';
      };

      // Build filter args based on mode
      let filterArgs: string[];

      if (coverMode === 'blend') {
        // DELOGO: interpolates surrounding pixels — best quality for watermark removal
        const delogoChain = mapped
          .map(rect => `delogo=x=${rect.x}:y=${rect.y}:w=${rect.w}:h=${rect.h}`)
          .join(',');
        filterArgs = ['-vf', delogoChain + getScale()];
      } else if (coverMode === 'blur') {
        // HEAVY BLUR: crop, blur hard, overlay back — clearly visible blur effect
        const r = mapped[0];
        const fc = `[0:v]split=2[main][bg];[bg]crop=${r.w}:${r.h}:${r.x}:${r.y},avgblur=sizeX=25:sizeY=25[blurred];[main][blurred]overlay=${r.x}:${r.y}` + getScale();
        filterArgs = ['-filter_complex', fc];
      } else {
        // BLACK BOX: simple drawbox fill
        const drawFilters = mapped
          .map(rect => `drawbox=x=${rect.x}:y=${rect.y}:w=${rect.w}:h=${rect.h}:color=black:t=fill`)
          .join(',');
        filterArgs = ['-vf', drawFilters + getScale()];
      }

      // Helper: write input file to FFmpeg FS
      const writeInput = async () => {
        try { ff.FS('unlink', 'input.mp4'); } catch { /* ignore */ }
        try { ff.FS('unlink', 'output.mp4'); } catch { /* ignore */ }
        ff.FS('writeFile', 'input.mp4', await fetchFile(videoFile));
      };

      // Helper: try running FFmpeg and return data or null
      const tryRun = async (args: string[]): Promise<Uint8Array | null> => {
        console.log('[FFmpeg]', args.join(' '));
        try {
          await ff.run(...args);
          const d = ff.FS('readFile', 'output.mp4');
          return (d && d.byteLength > 0) ? d : null;
        } catch {
          return null;
        }
      };

      // Stage 1: Try with audio copy
      await writeInput();
      let data = await tryRun(['-i', 'input.mp4', ...filterArgs, '-c:a', 'copy', 'output.mp4']);

      // Stage 2: Retry without audio (video might have no audio track)
      if (!data) {
        console.warn('[FFmpeg] Stage 1 failed, retrying without audio…');
        await writeInput();
        data = await tryRun(['-i', 'input.mp4', ...filterArgs, '-an', 'output.mp4']);
      }

      // Stage 3: Fallback — if blur/delogo filter crashed, use simple drawbox
      if (!data && coverMode !== 'color') {
        console.warn('[FFmpeg] Stage 2 failed, falling back to drawbox…');
        const fallbackVf = mapped
          .map(rect => `drawbox=x=${rect.x}:y=${rect.y}:w=${rect.w}:h=${rect.h}:color=black:t=fill`)
          .join(',') + getScale();
        await writeInput();
        data = await tryRun(['-i', 'input.mp4', '-vf', fallbackVf, '-an', 'output.mp4']);
        if (data) addToast('info', 'Used drawbox fallback — advanced filter was not supported for this video.');
      }

      if (!data) throw new Error('FFmpeg could not process this video. Try a different video format or removal mode.');

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      setProcessedUrl(URL.createObjectURL(new Blob([data.buffer as any], { type: 'video/mp4' })));
      setStatus('success');
      addToast('success', 'Watermark removed!');
      try { ff.FS('unlink', 'input.mp4'); } catch { /* ignore */ }
      try { ff.FS('unlink', 'output.mp4'); } catch { /* ignore */ }

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } catch (err: any) {
      setStatus('error');
      setErrorMsg(err.message || 'Processing failed');
      addToast('error', `Failed: ${(err.message || '').slice(0, 120)}`);
      console.error('[processVideo]', err);
    }
  };

  // ─── Process Image with Canvas API ──────────────────────────────────────────
  const processImage = async () => {
    if (rects.length === 0 || !imageFile || !imageRef.current) return;
    setStatus('processing'); setProgress(0); setErrorMsg('');

    try {
      const img = imageRef.current;
      const NW = img.naturalWidth, NH = img.naturalHeight;
      const sx = NW / img.clientWidth, sy = NH / img.clientHeight;

      const canvas = document.createElement('canvas');
      canvas.width = NW;
      canvas.height = NH;
      const ctx = canvas.getContext('2d')!;

      // Draw original image
      ctx.drawImage(img, 0, 0, NW, NH);
      setProgress(30);

      // Map display coords → image coords
      const mapped = rects.map(r => ({
        x: Math.max(0, Math.round(r.x * sx)),
        y: Math.max(0, Math.round(r.y * sy)),
        w: Math.min(NW, Math.round(r.w * sx)),
        h: Math.min(NH, Math.round(r.h * sy)),
      }));

      // ── LaMa AI Inpainting mode ──────────────────────────────────────────
      if (coverMode === 'lama') {
        setLamaStatus('Loading LaMa AI model…');
        setProgress(10);
        const resultCanvas = await lamaInpaint(
          canvas,
          mapped,
          8,
          (msg) => {
            setLamaStatus(msg);
            if (msg.includes('Preparing')) setProgress(30);
            else if (msg.includes('Running')) setProgress(50);
            else if (msg.includes('Reconstructing')) setProgress(80);
            else if (msg.includes('complete')) setProgress(95);
          }
        );

        // Export result canvas as blob
        const blob = await new Promise<Blob>((resolve, reject) => {
          resultCanvas.toBlob((b) => b ? resolve(b) : reject(new Error('Canvas export failed')), 'image/png', 1.0);
        });

        setProcessedUrl(URL.createObjectURL(blob));
        setStatus('success');
        setProgress(100);
        setLamaStatus('');
        addToast('success', '🧠 AI LaMa inpainting complete!');
        return;
      }

      // ── Other modes (blend, blur, color) ─────────────────────────────────
      for (const rect of mapped) {
        if (coverMode === 'blend') {
          // Interpolate from surrounding pixels (simple inpainting)
          const imgData = ctx.getImageData(0, 0, NW, NH);
          const d = imgData.data;
          const pad = 4; // sample border
          for (let py = rect.y; py < rect.y + rect.h && py < NH; py++) {
            for (let px = rect.x; px < rect.x + rect.w && px < NW; px++) {
              // Bilinear interpolation from edges
              const rx = (px - rect.x) / Math.max(1, rect.w - 1);
              const ry = (py - rect.y) / Math.max(1, rect.h - 1);
              // Sample border pixels
              const topX = Math.min(NW - 1, px);
              const topY = Math.max(0, rect.y - pad);
              const botY = Math.min(NH - 1, rect.y + rect.h + pad - 1);
              const leftX = Math.max(0, rect.x - pad);
              const rightX = Math.min(NW - 1, rect.x + rect.w + pad - 1);
              const tIdx = (topY * NW + topX) * 4;
              const bIdx = (botY * NW + topX) * 4;
              const lIdx = (py * NW + leftX) * 4;
              const rIdx = (py * NW + rightX) * 4;
              const idx = (py * NW + px) * 4;
              for (let c = 0; c < 3; c++) {
                const top = d[tIdx + c], bot = d[bIdx + c];
                const left = d[lIdx + c], right = d[rIdx + c];
                d[idx + c] = Math.round(
                  (1 - ry) * top + ry * bot + (1 - rx) * left + rx * right
                ) / 2;
              }
            }
          }
          ctx.putImageData(imgData, 0, 0);
        } else if (coverMode === 'blur') {
          // Heavy blur on the region
          const tempCanvas = document.createElement('canvas');
          tempCanvas.width = rect.w;
          tempCanvas.height = rect.h;
          const tempCtx = tempCanvas.getContext('2d')!;
          tempCtx.drawImage(canvas, rect.x, rect.y, rect.w, rect.h, 0, 0, rect.w, rect.h);
          // Apply blur by scaling down and up multiple times
          const blurCanvas = document.createElement('canvas');
          const scale = 0.08;
          blurCanvas.width = Math.max(1, Math.round(rect.w * scale));
          blurCanvas.height = Math.max(1, Math.round(rect.h * scale));
          const blurCtx = blurCanvas.getContext('2d')!;
          blurCtx.drawImage(tempCanvas, 0, 0, blurCanvas.width, blurCanvas.height);
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = 'high';
          ctx.drawImage(blurCanvas, 0, 0, blurCanvas.width, blurCanvas.height, rect.x, rect.y, rect.w, rect.h);
        } else {
          // Black box
          ctx.fillStyle = '#000';
          ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
        }
      }

      setProgress(80);

      // Export as blob
      const blob = await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob((b) => b ? resolve(b) : reject(new Error('Canvas export failed')), 'image/png', 1.0);
      });

      setProcessedUrl(URL.createObjectURL(blob));
      setStatus('success');
      setProgress(100);
      addToast('success', 'Watermark removed from image!');
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } catch (err: any) {
      setStatus('error');
      setErrorMsg(err.message || 'Image processing failed');
      addToast('error', `Failed: ${(err.message || '').slice(0, 120)}`);
    }
  };

  const handleProcess = () => {
    if (mediaType === 'image') processImage();
    else processVideo();
  };

  const resetAll = () => {
    setVideoFile(null); setVideoUrl(''); setImageFile(null); setImageUrl('');
    setProcessedUrl(''); setRects([]); setCurrentRect(null); setErrorMsg('');
    setStatus('idle'); setVideoInfo(null); setShowComparison(false); setDetectMsg('');
    setMediaType('video');
  };

  // ─── Render ────────────────────────────────────────────────────────────────
  return (
    <>
      {/* Navbar */}
      <nav className="navbar">
        <span className="navbar-brand">✂ Watermark Remover</span>
      </nav>

      <div className="container">
        <ToastContainer toasts={toasts} onRemove={removeToast} />

        {/* Hero */}
        <div className="hero">
          <div className="ai-badge"><Scissors size={12} /> AI Powered</div>
          <h1>Remove <span>Watermarks</span><br />Instantly & Free</h1>
          <p className="hero-sub">Upload your video or image — AI detects & removes watermarks. 100% in your browser, no upload to any server.</p>
        </div>

        {/* FFmpeg Loading */}
        {status === 'loading-ffmpeg' && (
          <div className="center-card">
            <Anchor className="upload-icon loader-spinner" />
            <p className="status-label">Initializing AI Engine…</p>
            <p className="status-sub">One-time setup, takes a few seconds.</p>
          </div>
        )}

        {/* FFmpeg Error */}
        {status === 'error' && !hasFile && (
          <div className="error-card">
            <XCircle size={40} />
            <h3>Engine Failed to Load</h3>
            <p>{errorMsg}</p>
            <button className="sec-btn" onClick={() => window.location.reload()}>Retry</button>
          </div>
        )}

        {/* Upload Zone */}
        {status !== 'loading-ffmpeg' && !hasFile && status !== 'error' && (
          <label
            className={`upload-zone${isDraggingFile ? ' drag-over' : ''}`}
            onDragOver={handleDragOver} onDragLeave={handleDragLeave} onDrop={handleDrop}
          >
            <UploadCloud className="upload-icon" />
            <h2>Upload Your Video or Image</h2>
            <p style={{ color: 'var(--muted)', fontSize: '0.95rem' }}>Drag & drop, click to select, or <strong>Ctrl+V</strong> to paste image</p>
            <div className="upload-steps">
              <div className="step"><span className="step-num">1</span>Upload file</div>
              <div className="step-arrow">→</div>
              <div className="step"><span className="step-num">2</span>Mark watermarks</div>
              <div className="step-arrow">→</div>
              <div className="step"><span className="step-num">3</span>Click Remove</div>
            </div>
            <p className="upload-hint">Supports MP4, WebM, MOV, PNG, JPG, WebP · Max 500 MB</p>
            <input type="file" accept="video/*,image/*" hidden onChange={handleFileUpload} />
          </label>
        )}

        {/* Editor */}
        {hasFile && !processedUrl && (
          <div className="editor-container">

            {/* File info */}
            {videoInfo && (
              <div className="file-info-bar">
                <Info size={13} />
                <span className="file-name">{(videoFile || imageFile)?.name}</span>
                <span className="dot">·</span>
                {mediaType === 'image' && <><ImageIcon size={13} /> <span className="dot">·</span></>}
                <span>{videoInfo.w}×{videoInfo.h}</span>
                <span className="dot">·</span>
                <span>{videoInfo.size} MB</span>
              </div>
            )}

            {/* Detection banner */}
            {detectMsg && (
              <div className={`detect-banner ${detectMsg.startsWith('✅') ? 'success' : detectMsg.startsWith('⚠️') ? 'warn' : 'info'}`}>
                {status === 'detecting' && <span className="btn-spinner" />}
                <span>{detectMsg}</span>
              </div>
            )}

            {/* Video area */}
            <div className="video-area">
              <div className="video-wrapper">
                {mediaType === 'video' ? (
                  <video
                    ref={videoRef} src={videoUrl} muted
                    style={{ maxWidth: '100%', maxHeight: '60vh', display: 'block', position: 'relative' }}
                    onLoadedData={handleVideoReady}
                  />
                ) : (
                  <img
                    ref={imageRef} src={imageUrl}
                    alt="Upload"
                    style={{ maxWidth: '100%', maxHeight: '60vh', display: 'block', position: 'relative' }}
                    onLoad={handleImageReady}
                  />
                )}
                <div
                  className={`video-overlay${status === 'detecting' ? ' scanning' : ''}`}
                  style={{
                    width: (mediaType === 'video' ? videoRef.current?.clientWidth : imageRef.current?.clientWidth) ?? '100%',
                    height: (mediaType === 'video' ? videoRef.current?.clientHeight : imageRef.current?.clientHeight) ?? '100%',
                    position: 'absolute',
                    top: '50%', left: '50%',
                    transform: 'translate(-50%, -50%)',
                  }}
                  onMouseDown={startDrawing} onMouseMove={draw}
                  onMouseUp={endDrawing} onMouseLeave={endDrawing}
                  onTouchStart={startDrawing} onTouchMove={draw} onTouchEnd={endDrawing}
                >
                  {status === 'detecting' && <div className="scan-line" />}

                  {rects.map((r, i) => (
                    <div key={i} className="selection-box"
                      style={{ left: r.x, top: r.y, width: r.w, height: r.h, pointerEvents: 'auto' }}>
                      <span className="rect-label">#{i + 1}</span>
                      <button className="rect-remove"
                        onClick={e => { e.stopPropagation(); setRects(p => p.filter((_, idx) => idx !== i)); }}>
                        ×
                      </button>
                    </div>
                  ))}
                  {currentRect && (
                    <div className="selection-box drawing"
                      style={{ left: currentRect.x, top: currentRect.y, width: currentRect.w, height: currentRect.h }} />
                  )}
                </div>
              </div>
              {mediaType === 'video' && <VideoControls videoRef={videoRef} />}
            </div>

            {/* Toolbar */}
            <div className="selection-toolbar">
              <div className="sel-count">
                <span>{rects.length} region{rects.length !== 1 ? 's' : ''} selected</span>
                {rects.length > 0 && <span className="hint"> · Ctrl+Z to undo</span>}
              </div>
              <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
                {/* Logo upload */}
                <label className="icon-btn" style={{ cursor: 'pointer' }}>
                  <UploadCloud size={14} />
                  {logoFile ? 'Change Logo' : 'Upload Logo'}
                  <input type="file" accept="image/*" hidden onChange={handleLogoUpload} />
                </label>
                {logoUrl && (
                  <img src={logoUrl} alt="logo" style={{ height: 28, borderRadius: 4, border: '1px solid var(--accent)' }} />
                )}
                <button className="icon-btn" onClick={scanForLogo}
                  disabled={!logoImgRef.current || status === 'processing' || status === 'detecting'}>
                  <Search size={14} /> Find & Mark
                </button>
                <button className="icon-btn" disabled={rects.length === 0 || status === 'detecting'}
                  onClick={() => setRects(p => p.slice(0, -1))}>
                  <RotateCcw size={14} /> Undo
                </button>
                <button className="icon-btn danger" disabled={rects.length === 0 || status === 'detecting'}
                  onClick={() => setRects([])}>
                  <Trash2 size={14} /> Clear All
                </button>
              </div>
            </div>

            {/* Info tip */}
            <div className="info-alert">
              <Eraser size={16} />
              <span>AI auto-detected watermark regions are highlighted. You can also <strong>draw manually</strong> on the video. Use playback controls to seek to the right frame.</span>
            </div>

            {/* Removal mode */}
            <div className="settings-section">
              <div className="settings-title"><SlidersHorizontal size={14} /> Removal Mode</div>
              <div className="radio-group">
                {(['lama', 'blend', 'blur', 'color'] as CoverMode[]).map(m => (
                  <label key={m} className={`radio-card${coverMode === m ? ' active' : ''}${m === 'lama' ? ' premium' : ''}`}>
                    <input type="radio" value={m} checked={coverMode === m} onChange={() => setCoverMode(m)} />
                    <span className="radio-label">
                      {m === 'lama' ? '🧠 AI LaMa' : m === 'blend' ? '✨ AI Blend' : m === 'blur' ? '🌫️ Blur' : '⬛ Black Box'}
                      {m === 'lama' && <span className="premium-badge">PRO</span>}
                    </span>
                    <span className="radio-desc">
                      {m === 'lama' ? 'Deep learning inpainting — best quality' : m === 'blend' ? 'Pixel interpolation' : m === 'blur' ? 'Smooth cover' : 'Solid fill'}
                    </span>
                    {m === 'lama' && mediaType === 'video' && <span className="radio-desc" style={{ color: 'var(--cyan)', fontSize: '0.7rem' }}>AI processes every frame · Slower but best result</span>}
                  </label>
                ))}
              </div>
              {coverMode === 'lama' && lamaStatus && (
                <div className="detect-banner info" style={{ marginTop: '0.5rem' }}>
                  <span className="btn-spinner" />
                  <span>{lamaStatus}</span>
                </div>
              )}
            </div>

            {/* Upscale (video only) */}
            {mediaType === 'video' && (
              <div className="settings-section">
                <div className="settings-title"><ZoomIn size={14} /> Upscale Output</div>
                <div className="radio-group">
                  {(['none', '1080p', '4k', '2x'] as UpscaleMode[]).map(m => (
                    <label key={m} className={`radio-card${upscaleMode === m ? ' active' : ''}`}>
                      <input type="radio" value={m} checked={upscaleMode === m} onChange={() => setUpscaleMode(m)} />
                      <span className="radio-label">{m === 'none' ? 'Original' : m === '1080p' ? '📺 1080p' : m === '4k' ? '🎥 4K' : '🔍 2×'}</span>
                    </label>
                  ))}
                </div>
              </div>
            )}

            {/* Error */}
            {errorMsg && status === 'error' && (
              <div className="error-inline"><XCircle size={15} /><span>{errorMsg}</span></div>
            )}

            {/* Progress */}
            {status === 'processing' && (
              <div className="progress-wrap">
                <div className="progress-labels"><span>Processing…</span><span>{Math.round(progress)}%</span></div>
                <div className="progress-container">
                  <div className="progress-bar" style={{ width: `${progress}%` }} />
                </div>
              </div>
            )}

            {/* Action buttons */}
            <div className="controls">
              <button className="sec-btn" onClick={resetAll}>Cancel</button>
              <button className="cta-btn" onClick={handleProcess}
                disabled={rects.length === 0 || status === 'processing' || status === 'detecting'}>
                {status === 'processing'
                  ? <><span className="btn-spinner" /> Processing…</>
                  : <><Eraser size={16} /> Remove Watermarks</>}
              </button>
            </div>
          </div>
        )}

        {/* Result */}
        {processedUrl && (
          <div className="editor-container">
            <div className="result-header">
              <CheckCircle2 size={22} className="success-icon" />
              <h2>Processing Complete!</h2>
            </div>
            <div className="comparison-toggle">
              <button className={`toggle-btn${!showComparison ? ' active' : ''}`} onClick={() => setShowComparison(false)}>After</button>
              <button className={`toggle-btn${showComparison ? ' active' : ''}`} onClick={() => setShowComparison(true)}>Before / After</button>
            </div>
            {showComparison ? (
              <div className="comparison-grid">
                <div className="compare-pane"><span className="compare-label">Original</span>
                  {mediaType === 'video'
                    ? <video src={videoUrl} controls style={{ width: '100%' }} />
                    : <img src={imageUrl} alt="Original" style={{ width: '100%' }} />}
                </div>
                <div className="compare-pane"><span className="compare-label">Processed</span>
                  {mediaType === 'video'
                    ? <video src={processedUrl} controls style={{ width: '100%' }} />
                    : <img src={processedUrl} alt="Processed" style={{ width: '100%' }} />}
                </div>
              </div>
            ) : (
              <div style={{ background: '#000', borderRadius: '0.5rem', overflow: 'hidden' }}>
                {mediaType === 'video'
                  ? <video src={processedUrl} controls style={{ maxWidth: '100%', maxHeight: '60vh', display: 'block', margin: '0 auto' }} />
                  : <img src={processedUrl} alt="Result" style={{ maxWidth: '100%', maxHeight: '60vh', display: 'block', margin: '0 auto' }} />}
              </div>
            )}
            <div className="controls" style={{ justifyContent: 'center', gap: '1rem' }}>
              <button className="sec-btn" onClick={resetAll}>Process Another File</button>
              <a href={processedUrl} download={mediaType === 'video' ? 'watermark-removed.mp4' : 'watermark-removed.png'} style={{ textDecoration: 'none' }}>
                <button className="cta-btn" style={{ width: 'auto' }}><Download size={16} /> Download Result</button>
              </a>
            </div>
          </div>
        )}

        {/* How It Works */}
        {!hasFile && status !== 'loading-ffmpeg' && status !== 'error' && (
          <div className="how-section">
            <div className="divider" />
            <h2>How to Remove <span>Watermarks</span></h2>
            <div className="how-steps">
              <div className="how-step">
                <div className="how-step-num">1</div>
                <strong>Upload File</strong>
                <p>Drag & drop or click to upload your video or image. MP4, WebM, MOV, PNG, JPG supported.</p>
              </div>
              <div className="how-step">
                <div className="how-step-num">2</div>
                <strong>Mark Watermarks</strong>
                <p>AI auto-detects or draw manually on watermark regions to select them.</p>
              </div>
              <div className="how-step">
                <div className="how-step-num">3</div>
                <strong>Remove & Download</strong>
                <p>Click "Remove Watermarks" and download your clean file instantly.</p>
              </div>
            </div>
          </div>
        )}

        <footer className="app-footer">
          <p>100% local processing · No data uploaded · Powered by FFmpeg.wasm</p>
        </footer>
      </div>
    </>
  );
}

export default App;
