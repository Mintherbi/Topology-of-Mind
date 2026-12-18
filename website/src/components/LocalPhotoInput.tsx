import { useEffect, useRef, useState } from 'react';
import { Camera, ImageUp, ScanLine, X } from 'lucide-react';
import type { LocalStudy, Prediction } from '../localResearch';

function snapshot(source: ImageBitmap | HTMLVideoElement, width: number, height: number) {
  if (!width || !height || width * height > 25000000) throw new Error('Invalid image size');
  const scale = Math.min(1, 640 / Math.max(width, height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  canvas.getContext('2d')!.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/png');
}

function stop(stream: MediaStream | null) {
  stream?.getTracks().forEach(track => track.stop());
}

export default function LocalPhotoInput({ api, onPrediction }: {
  api: LocalStudy;
  onPrediction: (prediction: Prediction) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const file = useRef<HTMLInputElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const session = useRef<AbortController | null>(null);
  const [image, setImage] = useState('');
  const [error, setError] = useState('');
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);

  function discard() {
    session.current?.abort();
    session.current = null;
    stop(stream.current);
    stream.current = null;
    if (video.current) video.current.srcObject = null;
  }

  useEffect(() => discard, []);

  function clear() {
    discard();
    setImage('');
    setReady(false);
    setError('');
    setBusy(false);
  }

  async function open(input?: File) {
    clear();
    const controller = new AbortController();
    session.current = controller;
    dialog.current?.showModal();
    try {
      if (input) {
        if (!['image/png', 'image/jpeg', 'image/webp'].includes(input.type) || input.size > 8 * 1024 * 1024) {
          throw new Error('Invalid photo');
        }
        const bitmap = await createImageBitmap(input);
        try {
          if (!controller.signal.aborted) setImage(snapshot(bitmap, bitmap.width, bitmap.height));
        } finally {
          bitmap.close();
        }
      } else {
        const camera = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        if (controller.signal.aborted) return stop(camera);
        const track = camera.getVideoTracks()[0];
        if (!camera.active || !track) throw new Error('Camera disconnected');
        stream.current = camera;
        track.onended = () => {
          if (stream.current === camera) {
            discard();
            setReady(false);
            setError('Camera disconnected');
          }
        };
        video.current!.srcObject = camera;
        await video.current!.play();
      }
    } catch {
      if (!controller.signal.aborted) {
        discard();
        setError(input ? 'Expected a JPEG, PNG or WebP up to 8 MB and 25 MP.' : 'Camera unavailable');
      }
    }
  }

  function capture() {
    const source = video.current!;
    try {
      setImage(snapshot(source, source.videoWidth, source.videoHeight));
    } catch {
      setError('Frame unavailable');
    } finally {
      stop(stream.current);
      stream.current = null;
      source.srcObject = null;
    }
  }

  async function predict() {
    const controller = session.current;
    if (!controller || !image || busy) return;
    setBusy(true);
    setError('');
    try {
      const result = await api.encode(image, controller.signal);
      if (controller.signal.aborted) return;
      dialog.current?.close();
      onPrediction(result);
    } catch {
      if (!controller.signal.aborted) setError('Local prediction failed');
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return <div className="photo-actions">
    <input ref={file} type="file" hidden accept="image/png,image/jpeg,image/webp" aria-label="Local photo" onChange={event => {
      const input = event.target.files?.[0];
      event.target.value = '';
      if (input) void open(input);
    }} />
    <button className="photo-action" onClick={() => file.current?.click()}><ImageUp /> Local photo</button>
    <button className="photo-icon" aria-label="Open camera" title="Open camera" onClick={() => open()}><Camera /></button>
    <dialog ref={dialog} className="photo-input" aria-label="Local photo prediction" onClose={clear}>
      <div className="photo-line"><h2>Local prediction</h2>
        <button className="photo-icon" aria-label="Discard input" title="Discard input" onClick={() => dialog.current?.close()}><X /></button>
      </div>
      <video hidden={!!image || !!error} ref={video} muted playsInline onCanPlay={() => setReady(true)} />
      {image && <img src={image} alt="Local input preview" />}
      {error && <p role="alert">{error}</p>}
      <div className="photo-line"><small>This PC only</small>
        {image ? <button className="photo-primary" disabled={busy} onClick={predict}><ScanLine />{busy ? 'Predicting' : 'Predict locally'}</button>
          : <button className="photo-primary" disabled={!ready || !!error} onClick={capture}><Camera /> Capture frame</button>}
      </div>
    </dialog>
  </div>;
}