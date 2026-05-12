import { ChangeEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Camera, ImagePlus, Play, Square, Video } from 'lucide-react';
import BrainScene from '../components/BrainScene';
import TopologyMorphScene from '../components/TopologyMorphScene';
import { runClientEncoding } from '../clientInference';
import { getApiBaseUrl, getPublicAssetUrl, getPublicAssetUrlMap } from '../dataClient';
import { REGION_COLORS } from '../fallbackData';
import type { EncodingCustomPrediction, EncodingInferenceResponse, EncodingMetric, EncodingPredictionSample, Point3D, SiteData, TopologyFrame, TopologyRegion } from '../types';
import { buildTopologyStepLayouts, type StepLayout } from '../utils/topologyLayouts';

interface EncodingPageProps {
  data: SiteData;
}

const MAX_ENCODING_TOPOLOGY_POINTS = 220;
const TOPOLOGY_DISTRIBUTION_BINS = 14;
const COORDINATE_DISTRIBUTION_BINS = 10;
const ALLEN_REGION_MODEL_URLS: Record<string, string> = {
  VISp: '/models/allen_ccf/VISp_385.obj',
  VISl: '/models/allen_ccf/VISl_409.obj',
  VISam: '/models/allen_ccf/VISam_394.obj',
  VISpm: '/models/allen_ccf/VISpm_533.obj',
  VISrl: '/models/allen_ccf/VISrl_417.obj',
  CA1: '/models/allen_ccf/CA1_382.obj',
  DG: '/models/allen_ccf/DG_726.obj'
};

interface TopologyDistributionBin {
  start: number;
  end: number;
  probability: number;
}

interface TopologyDistributionSummary {
  bins: TopologyDistributionBin[];
  mean: number;
  stdDev: number;
  meanDeviation: number;
  entropy: number;
  peakProbability: number;
  sampleCount: number;
}

interface EncodingTopologyAtlasItem {
  topology: TopologyRegion;
  layouts: Record<string, StepLayout>;
  distribution: TopologyDistributionSummary;
  color: string;
  currentFrame: number;
}

interface LiveEncodingSource {
  imageDataUrl: string;
  imageName: string;
}

type InputMode = 'upload' | 'webcam';

type LiveEncodingResult = { ok: true } | { ok: false; message: string };

interface TopologyCoordinateReadoutItem {
  id: string;
  label: string;
  value: number;
}

interface CoordinateDistributionBin {
  start: number;
  end: number;
  probability: number;
}

interface CoordinateAxisDistributionSummary extends TopologyCoordinateReadoutItem {
  min: number;
  max: number;
  bins: CoordinateDistributionBin[];
  peakProbability: number;
}

function formatNumber(value: number | null | undefined, digits = 3): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : 'n/a';
}

function formatLabel(value: string | number | null | undefined): string {
  if (value === null || typeof value === 'undefined' || value === '') return 'n/a';
  return String(value);
}

function isFrameStyleLabel(value: string): boolean {
  return /^frame(?:[_\s-]*\d+)?(?:\.[a-z0-9]+)?$/i.test(value.trim());
}

function displayImageLabel(value: string | number | null | undefined, fallback: string): string {
  const label = formatLabel(value);
  return isFrameStyleLabel(label) ? fallback : label;
}

function getMetric(metrics: EncodingMetric[], region: string): EncodingMetric | undefined {
  return metrics.find((metric) => metric.region === region);
}

function getCustomPrediction(predictions: EncodingCustomPrediction[], region: string): EncodingCustomPrediction | undefined {
  return predictions.find((prediction) => prediction.region === region);
}

function sampleEvenly<T>(items: T[], maxItems: number): T[] {
  if (items.length <= maxItems) return items;
  if (maxItems <= 1) return items.slice(0, Math.max(0, maxItems));
  const lastIndex = items.length - 1;
  return Array.from({ length: maxItems }, (_, index) => items[Math.round((index / (maxItems - 1)) * lastIndex)]);
}

function attachRegion<T extends Point3D>(points: T[], region: string): T[] {
  return points.map((point) => (point.region === region ? point : { ...point, region }));
}

function topologyFrames(topology: TopologyRegion): TopologyFrame[] {
  const source = topology.trajectory?.length ? topology.trajectory : topology.points;
  return attachRegion(sampleEvenly(source as TopologyFrame[], MAX_ENCODING_TOPOLOGY_POINTS), topology.region);
}

function topologyPointCloud(topology: TopologyRegion): Point3D[] {
  const source = topology.points.length ? topology.points : topology.trajectory ?? [];
  return attachRegion(sampleEvenly(source, MAX_ENCODING_TOPOLOGY_POINTS), topology.region);
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function summarizeTopologyDistribution(values: number[], binCount = TOPOLOGY_DISTRIBUTION_BINS): TopologyDistributionSummary {
  const safeValues = values.map(clamp01).filter((value) => Number.isFinite(value));
  const sampleCount = safeValues.length;
  const counts = Array.from({ length: binCount }, () => 0);
  safeValues.forEach((value) => {
    const binIndex = Math.min(binCount - 1, Math.floor(value * binCount));
    counts[binIndex] += 1;
  });

  const probabilities = counts.map((count) => count / Math.max(sampleCount, 1));
  const mean = safeValues.reduce((sum, value) => sum + value, 0) / Math.max(sampleCount, 1);
  const variance = safeValues.reduce((sum, value) => sum + (value - mean) ** 2, 0) / Math.max(sampleCount, 1);
  const stdDev = Math.sqrt(variance);
  const meanDeviation = safeValues.reduce((sum, value) => sum + Math.abs(value - mean), 0) / Math.max(sampleCount, 1);
  const entropy = probabilities.reduce((sum, probability) => (probability > 0 ? sum - probability * Math.log2(probability) : sum), 0);

  return {
    bins: probabilities.map((probability, index) => ({
      start: index / binCount,
      end: (index + 1) / binCount,
      probability
    })),
    mean,
    stdDev,
    meanDeviation,
    entropy,
    peakProbability: Math.max(...probabilities, 0),
    sampleCount
  };
}

function CoordinateAxisDistributionCharts({ axes, color }: { axes: CoordinateAxisDistributionSummary[]; color: string }) {
  const width = 260;
  const height = 42;
  const paddingX = 6;
  const paddingTop = 5;
  const paddingBottom = 8;
  const chartHeight = height - paddingTop - paddingBottom;
  const chartWidth = width - paddingX * 2;

  return (
    <div className="encoding-coordinate-distributions" aria-label="Coordinate axis probability distributions">
      {axes.map((axis) => {
        const maxProbability = Math.max(axis.peakProbability, 1 / Math.max(axis.bins.length, 1));
        const barGap = 2;
        const barWidth = (chartWidth - barGap * (axis.bins.length - 1)) / Math.max(axis.bins.length, 1);
        const markerX = paddingX + ((axis.value - axis.min) / (axis.max - axis.min || 1)) * chartWidth;
        return (
          <div className="encoding-coordinate-distribution-row" key={axis.id}>
            <span>{axis.label}</span>
            <svg viewBox={`0 0 ${width} ${height}`} className="encoding-coordinate-distribution" role="img" aria-label={`${axis.label} probability distribution`}>
              {axis.bins.map((bin, index) => {
                const barHeight = (bin.probability / maxProbability) * chartHeight;
                const x = paddingX + index * (barWidth + barGap);
                const y = height - paddingBottom - barHeight;
                return <rect key={`${axis.id}-${bin.start}`} x={x} y={y} width={barWidth} height={barHeight} rx="2" style={{ '--bar-color': color } as React.CSSProperties} />;
              })}
              <line className="coordinate-live-marker" x1={markerX} x2={markerX} y1={paddingTop - 2} y2={height - paddingBottom + 4} />
            </svg>
          </div>
        );
      })}
    </div>
  );
}

function StaticTopologyPreview({ layout, color, region }: { layout: StepLayout; color: string; region: string }) {
  const points = sampleEvenly(layout.points, 48);
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const minX = Math.min(...xs, -1);
  const maxX = Math.max(...xs, 1);
  const minY = Math.min(...ys, -1);
  const maxY = Math.max(...ys, 1);
  const width = 240;
  const height = 150;
  const padding = 18;
  const scaleX = (value: number) => padding + ((value - minX) / (maxX - minX || 1)) * (width - padding * 2);
  const scaleY = (value: number) => height - padding - ((value - minY) / (maxY - minY || 1)) * (height - padding * 2);
  const path = points.map((point, index) => `${index === 0 ? 'M' : 'L'} ${scaleX(point.x).toFixed(1)} ${scaleY(point.y).toFixed(1)}`).join(' ');

  return (
    <svg className="encoding-topology-static-map" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${region} topology preview`}>
      <path d={path} style={{ '--topology-preview-color': color } as React.CSSProperties} />
      {points.map((point, index) => (
        <circle key={`${region}-${index}`} cx={scaleX(point.x)} cy={scaleY(point.y)} r={index === points.length - 1 ? 3.4 : 2.1} style={{ '--topology-preview-color': color } as React.CSSProperties} />
      ))}
    </svg>
  );
}

function coordinateEnergy(prediction: EncodingCustomPrediction | undefined): number {
  if (!prediction?.coordinates.length) return 0;
  const values = prediction.coordinates.map((coordinate) => Math.abs(Number(coordinate.value))).filter((value) => Number.isFinite(value));
  if (!values.length) return 0;
  const rms = Math.sqrt(values.reduce((sum, value) => sum + value * value, 0) / values.length);
  const circularRadius = prediction.circular?.radius;
  return Math.max(rms, typeof circularRadius === 'number' && Number.isFinite(circularRadius) ? circularRadius : 0);
}

function coordinateLabelForPolicy(policy: string, id: string, fallback: string): string {
  const normalizedId = id.toLowerCase();
  if (policy === 'transition_diffusion_2d') {
    if (normalizedId === 'diffusion_coord_1') return 'diffusion 1';
    if (normalizedId === 'diffusion_coord_2') return 'diffusion 2';
  }
  if (policy === 'density_diffusion_1d' && normalizedId === 'diffusion_coord_1') return 'density';
  if (policy === 'circular') {
    if (normalizedId === 'sin_theta') return 'sin theta';
    if (normalizedId === 'cos_theta') return 'cos theta';
    if (normalizedId === 'theta_deg') return 'theta deg';
  }
  return fallback || id;
}

function formatCoordinateValue(value: number): string {
  const absoluteValue = Math.abs(value);
  if (absoluteValue >= 10) return value.toFixed(1);
  if (absoluteValue >= 1) return value.toFixed(2);
  if (absoluteValue >= 0.01) return value.toFixed(3);
  return value.toFixed(4);
}

function topologyCoordinateReadout(
  policy: string,
  customPrediction: EncodingCustomPrediction | undefined,
  sample: EncodingPredictionSample | undefined
): TopologyCoordinateReadoutItem[] {
  const coordinates = customPrediction?.coordinates.length
    ? customPrediction.coordinates.map((coordinate) => ({
        id: coordinate.id,
        label: coordinateLabelForPolicy(policy, coordinate.id, coordinate.label),
        value: coordinate.value
      }))
    : (sample?.coordinates ?? [])
        .map((coordinate) => ({
          id: coordinate.id,
          label: coordinateLabelForPolicy(policy, coordinate.id, coordinate.label),
          value: coordinate.predValue ?? coordinate.trueValue
        }))
        .filter((coordinate): coordinate is TopologyCoordinateReadoutItem => typeof coordinate.value === 'number' && Number.isFinite(coordinate.value));

  if (policy !== 'circular' || !customPrediction?.circular) return coordinates;
  const circularExtras: TopologyCoordinateReadoutItem[] = [];
  if (typeof customPrediction.circular.thetaDeg === 'number' && Number.isFinite(customPrediction.circular.thetaDeg)) {
    circularExtras.push({ id: 'theta_deg', label: 'theta deg', value: customPrediction.circular.thetaDeg });
  }
  if (typeof customPrediction.circular.radius === 'number' && Number.isFinite(customPrediction.circular.radius)) {
    circularExtras.push({ id: 'radius', label: 'radius', value: customPrediction.circular.radius });
  }
  return [...coordinates, ...circularExtras];
}

function sampleCoordinateValue(sample: EncodingPredictionSample, id: string): number | null {
  if (id === 'theta_deg' || id === 'radius') {
    const sinTheta = sample.coordinates.find((coordinate) => coordinate.id === 'sin_theta');
    const cosTheta = sample.coordinates.find((coordinate) => coordinate.id === 'cos_theta');
    const sinValue = sinTheta?.predValue ?? sinTheta?.trueValue;
    const cosValue = cosTheta?.predValue ?? cosTheta?.trueValue;
    if (typeof sinValue !== 'number' || typeof cosValue !== 'number' || !Number.isFinite(sinValue) || !Number.isFinite(cosValue)) return null;
    if (id === 'radius') return Math.sqrt(sinValue ** 2 + cosValue ** 2);
    const thetaDeg = (Math.atan2(sinValue, cosValue) * 180) / Math.PI;
    return thetaDeg < 0 ? thetaDeg + 360 : thetaDeg;
  }

  const coordinate = sample.coordinates.find((item) => item.id === id);
  const value = coordinate?.predValue ?? coordinate?.trueValue;
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function coordinateAxisDistribution(
  coordinate: TopologyCoordinateReadoutItem,
  samples: EncodingPredictionSample[],
  binCount = COORDINATE_DISTRIBUTION_BINS
): CoordinateAxisDistributionSummary {
  const sampleValues = samples
    .map((sample) => sampleCoordinateValue(sample, coordinate.id))
    .filter((value): value is number => typeof value === 'number' && Number.isFinite(value));
  const values = sampleValues.length ? sampleValues : [coordinate.value];
  let min = Math.min(...values, coordinate.value);
  let max = Math.max(...values, coordinate.value);

  if (min === max) {
    const padding = Math.max(Math.abs(coordinate.value) * 0.1, 0.001);
    min -= padding;
    max += padding;
  }

  const range = max - min || 1;
  const counts = Array.from({ length: binCount }, () => 0);
  values.forEach((value) => {
    const binIndex = Math.min(binCount - 1, Math.max(0, Math.floor(((value - min) / range) * binCount)));
    counts[binIndex] += 1;
  });

  const probabilities = counts.map((count) => count / Math.max(values.length, 1));
  return {
    ...coordinate,
    min,
    max,
    bins: probabilities.map((probability, index) => ({
      start: min + (range * index) / binCount,
      end: min + (range * (index + 1)) / binCount,
      probability
    })),
    peakProbability: Math.max(...probabilities, 0)
  };
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => (typeof reader.result === 'string' ? resolve(reader.result) : reject(new Error('Could not read image.')));
    reader.onerror = () => reject(reader.error ?? new Error('Could not read image.'));
    reader.readAsDataURL(file);
  });
}

export default function EncodingPage({ data }: EncodingPageProps) {
  const apiBaseUrl = getApiBaseUrl(data.manifest);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const webcamIntervalRef = useRef<number | null>(null);
  const webcamInferenceInFlightRef = useRef(false);
  const [inputMode, setInputMode] = useState<InputMode>('upload');
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [selectedRegion, setSelectedRegion] = useState(data.encodingCustomPredictions[0]?.region ?? data.encoding[0]?.region ?? 'VISp');
  const [livePredictions, setLivePredictions] = useState<EncodingCustomPrediction[] | null>(null);
  const [livePredictionMeta, setLivePredictionMeta] = useState<EncodingInferenceResponse | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [isWebcamActive, setIsWebcamActive] = useState(false);
  const [webcamError, setWebcamError] = useState<string | null>(null);
  const [lastWebcamFrameAt, setLastWebcamFrameAt] = useState<number | null>(null);

  const regions = useMemo(() => {
    const regionSet = new Set<string>();
    data.regions.forEach((region) => regionSet.add(String(region.region)));
    data.encoding.forEach((metric) => regionSet.add(String(metric.region)));
    data.encodingCustomPredictions.forEach((prediction) => regionSet.add(String(prediction.region)));
    data.encodingPredictions.forEach((sample) => regionSet.add(String(sample.region)));
    return Array.from(regionSet);
  }, [data.encoding, data.encodingCustomPredictions, data.encodingPredictions, data.regions]);

  const samplesByRegion = useMemo(() => {
    const samples = new Map<string, EncodingPredictionSample[]>();
    data.encodingPredictions.forEach((sample) => {
      const region = String(sample.region);
      const regionSamples = samples.get(region) ?? [];
      regionSamples.push(sample);
      samples.set(region, regionSamples);
    });
    return samples;
  }, [data.encodingPredictions]);

  const activeRegion = regions.includes(String(selectedRegion)) ? String(selectedRegion) : regions[0] ?? 'VISp';
  const activeCustomPredictions = livePredictions?.length ? livePredictions : data.encodingCustomPredictions;
  const selectedCustomPrediction = getCustomPrediction(activeCustomPredictions, activeRegion);
  const selectedSample = samplesByRegion.get(activeRegion)?.[0];
  const staticPreviewImageUrl = getPublicAssetUrl(selectedCustomPrediction?.imageUrl ?? selectedCustomPrediction?.publicImagePath ?? selectedSample?.imageUrl ?? selectedSample?.publicImagePath);
  const previewImageUrl = previewUrl ?? staticPreviewImageUrl;
  const sampleDisplayName = displayImageLabel(selectedSample?.stimulusName, 'demo stimulus');
  const displayFileName = fileName ? displayImageLabel(fileName, 'uploaded image') : sampleDisplayName !== 'n/a' ? sampleDisplayName : displayImageLabel(selectedCustomPrediction?.imageName, 'demo stimulus');
  const brainModelUrl = getPublicAssetUrl(data.manifest?.dataset?.brainModel?.publicPath ?? data.manifest?.assets.brainModel ?? '/models/allen_ccf/grey_8.obj');
  const regionModelUrls = useMemo(() => getPublicAssetUrlMap(ALLEN_REGION_MODEL_URLS), []);
  const stimulusKey = inputMode === 'webcam'
    ? `webcam-live:${activeRegion}`
    : `${formatLabel(displayFileName)}:${activeRegion}:${selectedSample?.id ?? selectedCustomPrediction?.id ?? 'encoding'}`;

  const regionActivity = useMemo(() => {
    const energies = new Map<string, number>();
    regions.forEach((region) => {
      const custom = getCustomPrediction(activeCustomPredictions, region);
      const metric = getMetric(data.encoding, region);
      const energy = coordinateEnergy(custom);
      const reliability = Math.abs(custom?.validationMeanPearson ?? custom?.validationMeanR2 ?? metric?.meanPearson ?? metric?.meanR2 ?? 0);
      energies.set(region, energy + reliability * 0.22);
    });
    const maxEnergy = Math.max(...Array.from(energies.values()), 1e-6);
    return Object.fromEntries(
      Array.from(energies.entries()).map(([region, energy]) => {
        const coordinateState = Math.min(1, energy / maxEnergy);
        const activeBoost = region === activeRegion ? 0.26 : 0;
        return [region, Math.min(1, 0.1 + coordinateState * 0.72 + activeBoost)];
      })
    );
  }, [activeCustomPredictions, activeRegion, data.encoding, regions]);

  const topologyAtlas = useMemo<EncodingTopologyAtlasItem[]>(
    () =>
      data.topology.map((topology) => {
        const region = String(topology.region);
        const color = REGION_COLORS[region] ?? REGION_COLORS.Other;
        const layouts = buildTopologyStepLayouts({
          frames: topologyFrames(topology),
          topologyPoints: topologyPointCloud(topology),
          signalChannels: [],
          projectionMode: 'pca',
          policy: topology.policy,
          region,
          epsilon: 0.42
        });
        const distribution = summarizeTopologyDistribution(layouts.topology.points.map((point) => point.value));
        const currentFrame = Math.round(distribution.mean * Math.max(layouts.topology.points.length - 1, 0));
        return { topology, layouts, distribution, color, currentFrame };
      }),
    [data.topology]
  );

  const runBrowserEncoding = useCallback(async ({ imageDataUrl, imageName }: LiveEncodingSource): Promise<LiveEncodingResult> => {
    setIsPredicting(true);
    setPredictionError(null);
    try {
      const result = await runClientEncoding({ imageDataUrl, imageName, data });
      setLivePredictions(result.predictions);
      setLivePredictionMeta(result);
      if (result.predictions.length > 0 && !result.predictions.some((prediction) => String(prediction.region) === activeRegion)) {
        setSelectedRegion(String(result.predictions[0].region));
      }
      return { ok: true };
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Browser encoding failed.';
      setPredictionError(message);
      return { ok: false, message };
    } finally {
      setIsPredicting(false);
    }
  }, [activeRegion, data]);

  const runLiveEncoding = useCallback(async ({ imageDataUrl, imageName }: LiveEncodingSource): Promise<LiveEncodingResult> => {
    if (!apiBaseUrl) {
      return runBrowserEncoding({ imageDataUrl, imageName });
    }
    setIsPredicting(true);
    setPredictionError(null);
    try {
      const response = await fetch(`${apiBaseUrl}/api/encoding`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ imageDataUrl, imageName, includeLowConfidence: false })
      });
      if (!response.ok) {
        let message = `Encoding failed with HTTP ${response.status}`;
        try {
          const body = (await response.json()) as { detail?: string };
          if (body.detail) message = body.detail;
        } catch {
          // Keep the HTTP status message.
        }
        throw new Error(message);
      }
      const result = (await response.json()) as EncodingInferenceResponse;
      setLivePredictions(result.predictions);
      setLivePredictionMeta(result);
      if (result.predictions.length > 0 && !result.predictions.some((prediction) => String(prediction.region) === activeRegion)) {
        setSelectedRegion(String(result.predictions[0].region));
      }
      return { ok: true };
    } catch (error) {
      if (error instanceof TypeError) {
        return runBrowserEncoding({ imageDataUrl, imageName });
      }
      const message = error instanceof TypeError && apiBaseUrl
        ? `Could not reach live encoding API at ${apiBaseUrl}. Check that it is public, HTTPS, and allows this site with CORS.`
        : error instanceof Error
          ? error.message
          : 'Encoding failed.';
      setPredictionError(message);
      return { ok: false, message };
    } finally {
      setIsPredicting(false);
    }
  }, [activeRegion, apiBaseUrl, runBrowserEncoding]);

  const handleFile = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setInputMode('upload');
    setFileName(file.name);
    setPredictionError(null);
    void readFileAsDataUrl(file)
      .then((imageDataUrl) => {
        setPreviewUrl(imageDataUrl);
        return runLiveEncoding({ imageDataUrl, imageName: file.name });
      })
      .catch((error) => {
        setPredictionError(error instanceof Error ? error.message : 'Could not read image.');
      });
    event.currentTarget.value = '';
  };

  const stopWebcam = useCallback((updateState = true) => {
    if (webcamIntervalRef.current !== null) {
      window.clearInterval(webcamIntervalRef.current);
      webcamIntervalRef.current = null;
    }
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    mediaStreamRef.current = null;
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
    if (updateState) setIsWebcamActive(false);
  }, []);

  const startWebcam = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setWebcamError('Webcam capture is not supported by this browser.');
      return;
    }

    setWebcamError(null);
    setPredictionError(null);
    stopWebcam();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      mediaStreamRef.current = stream;
      if (!videoRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        mediaStreamRef.current = null;
        throw new Error('Webcam preview is unavailable.');
      }
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      setIsWebcamActive(true);
    } catch (error) {
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
      const message = error instanceof DOMException && (error.name === 'NotAllowedError' || error.name === 'SecurityError')
        ? 'Camera permission was denied.'
        : error instanceof Error
          ? error.message
          : 'Could not start webcam.';
      setWebcamError(message);
      setIsWebcamActive(false);
    }
  }, [stopWebcam]);

  const captureWebcamFrame = useCallback(async () => {
    if (webcamInferenceInFlightRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) {
      setWebcamError('Webcam capture surface is unavailable.');
      return;
    }
    if (!video.videoWidth || !video.videoHeight || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;

    webcamInferenceInFlightRef.current = true;
    try {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Could not read a frame from the webcam.');
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const imageDataUrl = canvas.toDataURL('image/jpeg', 0.82);
      const capturedAt = Date.now();
      const imageName = `webcam-frame-${new Date(capturedAt).toISOString().replace(/[:.]/g, '-')}.jpg`;
      setLastWebcamFrameAt(capturedAt);
      const result = await runLiveEncoding({ imageDataUrl, imageName });
      setWebcamError(result.ok ? null : result.message);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Could not capture a webcam frame.';
      setWebcamError(message);
      setPredictionError(message);
    } finally {
      webcamInferenceInFlightRef.current = false;
    }
  }, [runLiveEncoding]);

  useEffect(() => {
    if (inputMode !== 'webcam') {
      if (isWebcamActive || mediaStreamRef.current) stopWebcam();
      setWebcamError(null);
    }
  }, [inputMode, isWebcamActive, stopWebcam]);

  useEffect(() => {
    if (!isWebcamActive) return;
    const captureIfIdle = () => {
      if (!webcamInferenceInFlightRef.current) void captureWebcamFrame();
    };
    const initialCaptureId = window.setTimeout(captureIfIdle, 250);
    webcamIntervalRef.current = window.setInterval(captureIfIdle, 1000);
    return () => {
      window.clearTimeout(initialCaptureId);
      if (webcamIntervalRef.current !== null) {
        window.clearInterval(webcamIntervalRef.current);
        webcamIntervalRef.current = null;
      }
    };
  }, [captureWebcamFrame, isWebcamActive]);

  useEffect(() => () => stopWebcam(false), [stopWebcam]);

  const webcamStatusText = isWebcamActive
    ? isPredicting
      ? 'Sampling at 1 frame per second; inference running'
      : lastWebcamFrameAt
        ? `Last frame sampled ${new Date(lastWebcamFrameAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}`
        : 'Camera ready; sampling at 1 frame per second'
    : 'Camera is off';

  return (
    <section className="page-content encoding-page">
      <div className="section-heading compact tab-stage-heading">
        <p className="eyebrow">Image to intrinsic coordinate</p>
        <h1>Encoding</h1>
        <p>Upload an image and inspect predicted neural coordinates across visual regions.</p>
      </div>

      <div className="encoding-grid">
        <div className="encoding-left-stack">
          <aside className="tool-panel upload-panel">
            <div className="panel-title">
              <ImagePlus size={18} />
              <span>Stimulus input</span>
            </div>
            <div className="encoding-input-mode" role="tablist" aria-label="Encoding input mode">
              <button
                type="button"
                className={`encoding-mode-button ${inputMode === 'upload' ? 'active' : ''}`}
                aria-pressed={inputMode === 'upload'}
                onClick={() => setInputMode('upload')}
              >
                <ImagePlus size={15} />
                <span>Photo</span>
              </button>
              <button
                type="button"
                className={`encoding-mode-button ${inputMode === 'webcam' ? 'active' : ''}`}
                aria-pressed={inputMode === 'webcam'}
                onClick={() => setInputMode('webcam')}
              >
                <Video size={15} />
                <span>Webcam</span>
              </button>
            </div>
            {inputMode === 'upload' ? (
              <label
                className="image-preview encoding-upload-preview"
                aria-label={`Select image file. Current image: ${formatLabel(displayFileName)}`}
                tabIndex={0}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
              >
                {previewImageUrl ? <img src={previewImageUrl} alt="Stimulus preview" /> : <div className="preview-placeholder">No image selected</div>}
                <input ref={fileInputRef} type="file" accept="image/*" onChange={handleFile} />
              </label>
            ) : (
              <div className="webcam-input-body">
                <div className={`webcam-preview ${isWebcamActive ? 'active' : ''}`}>
                  <video
                    ref={videoRef}
                    muted
                    playsInline
                    autoPlay
                    aria-label="Live webcam preview"
                    onLoadedMetadata={() => {
                      if (isWebcamActive && !webcamInferenceInFlightRef.current) void captureWebcamFrame();
                    }}
                  />
                  {!isWebcamActive ? (
                    <div className="preview-placeholder">
                      <Camera size={20} />
                      <span>Camera off</span>
                    </div>
                  ) : null}
                </div>
                <canvas ref={canvasRef} className="webcam-hidden-canvas" aria-hidden="true" />
                <div className="webcam-controls">
                  {isWebcamActive ? (
                    <button type="button" className="secondary-action webcam-action" onClick={() => stopWebcam()}>
                      <Square size={15} />
                      <span>Stop</span>
                    </button>
                  ) : (
                    <button type="button" className="primary-action webcam-action" onClick={() => void startWebcam()}>
                      <Play size={15} />
                      <span>Start</span>
                    </button>
                  )}
                  <span className="webcam-status">{webcamStatusText}</span>
                </div>
                {webcamError ? <small className="encoding-inline-error">{webcamError}</small> : null}
              </div>
            )}
            <label className="field-label encoding-region-select">
              Region
              <select value={activeRegion} onChange={(event) => setSelectedRegion(event.target.value)}>
                {regions.map((region) => (
                  <option key={region} value={region}>
                    {region}
                  </option>
                ))}
              </select>
            </label>
            {inputMode === 'upload' && predictionError ? <small className="encoding-inline-error">{predictionError}</small> : null}
          </aside>
        </div>

        <div className="main-visual-panel encoding-brain">
          <BrainScene
            units={data.units}
            probeTracks={data.probeTracks}
            selectedRegion={activeRegion}
            stimulusKey={stimulusKey}
            renderQuality="balanced"
            brainModelUrl={brainModelUrl}
            regionModelUrls={regionModelUrls}
            regionActivity={regionActivity}
            sceneScale={1.5}
            sceneOffsetY={0.28}
            sceneOverscanX={0.02}
            sceneOverscanY={0.3}
            hideFallbackShellOnModelLoad
          />
          <div className="scene-overlay top-left">
            <strong>{activeRegion} encoding response</strong>
          </div>
        </div>

      </div>

      {topologyAtlas.length > 0 && (
        <section className="encoding-topology-atlas" aria-label="Regional topology state distributions">
          <div className="encoding-topology-rail">
            {topologyAtlas.map(({ topology, layouts, distribution, color, currentFrame }) => {
              const region = String(topology.region);
              const regionSamples = samplesByRegion.get(region) ?? [];
              const coordinateReadout = topologyCoordinateReadout(topology.policy, getCustomPrediction(activeCustomPredictions, region), regionSamples[0]);
              const coordinateDistributions = coordinateReadout.map((coordinate) => coordinateAxisDistribution(coordinate, regionSamples));
              const showCoordinateReadout = topology.policy !== 'circular';
              return (
                <article
                  key={region}
                  className={`encoding-topology-region-card ${region === activeRegion ? 'active' : ''}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => setSelectedRegion(region)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault();
                      setSelectedRegion(region);
                    }
                  }}
                  aria-pressed={region === activeRegion}
                >
                  <div className="encoding-topology-scene">
                    {region === activeRegion ? (
                      <TopologyMorphScene
                        layouts={layouts as ReturnType<typeof buildTopologyStepLayouts>}
                        activeStep="topology"
                        currentFrame={currentFrame}
                        color={color}
                        className="topology-morph-scene encoding-topology-morph-scene"
                        transitionDurationMs={360}
                      />
                    ) : (
                      <StaticTopologyPreview layout={layouts.topology} color={color} region={region} />
                    )}
                  </div>
                  <div className="encoding-topology-card-header">
                    <span className="region-dot" style={{ backgroundColor: color }} />
                    <strong>{region}</strong>
                    <small>{topology.policy.replaceAll('_', ' ')}</small>
                  </div>
                  {showCoordinateReadout && coordinateReadout.length ? (
                    <div
                      className="encoding-topology-coordinates"
                      style={{ '--coordinate-count': Math.min(coordinateReadout.length, 3) } as React.CSSProperties}
                      aria-label={`${region} ${topology.policy.replaceAll('_', ' ')} coordinates`}
                    >
                      {coordinateReadout.map((coordinate) => (
                        <span key={coordinate.id}>
                          <b>{coordinate.label}</b>
                          <strong>{formatCoordinateValue(coordinate.value)}</strong>
                        </span>
                      ))}
                    </div>
                  ) : null}
                  {coordinateDistributions.length ? <CoordinateAxisDistributionCharts axes={coordinateDistributions} color={color} /> : null}
                  <div className="encoding-topology-stats">
                    <span><b>mean</b><strong>{formatNumber(distribution.mean, 3)}</strong></span>
                    <span><b>std</b><strong>{formatNumber(distribution.stdDev, 3)}</strong></span>
                    <span><b>mean dev</b><strong>{formatNumber(distribution.meanDeviation, 3)}</strong></span>
                    <span><b>entropy</b><strong>{formatNumber(distribution.entropy, 2)}</strong></span>
                    <span><b>coverage</b><strong>{formatNumber(topology.coverage, 3)}</strong></span>
                    <span><b>n</b><strong>{distribution.sampleCount.toLocaleString()}</strong></span>
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}
    </section>
  );
}