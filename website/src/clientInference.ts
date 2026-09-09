import type {
  DecodingGenerationResponse,
  DecodingModelMetadata,
  EncodingCustomPrediction,
  EncodingInferenceResponse,
  EncodingPredictionSample,
  SiteData
} from './types';

interface ImageFeatures {
  width: number;
  height: number;
  meanRed: number;
  meanGreen: number;
  meanBlue: number;
  meanLuminance: number;
  contrast: number;
  saturation: number;
  edgeHorizontal: number;
  edgeVertical: number;
  centerX: number;
  centerY: number;
  aspectRatio: number;
  hash: number;
}

interface CoordinateRange {
  min: number;
  max: number;
  mean: number;
}

interface ClientEncodingRequest {
  imageDataUrl: string;
  imageName: string;
  data: SiteData;
}

interface ClientDecodingRequest {
  coordinates: Record<string, number>;
  seed: number;
  model: DecodingModelMetadata | null;
}

const FEATURE_CANVAS_SIZE = 96;
const DECODING_IMAGE_SIZE = 224;
const TWO_PI = Math.PI * 2;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

function finiteValue(value: number | null | undefined, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function stableHash(value: string): number {
  let hash = 2166136261;
  for (let charIndex = 0; charIndex < value.length; charIndex += 1) {
    hash ^= value.charCodeAt(charIndex);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0) / 4294967295;
}

function seededNoise(seed: number): number {
  const signal = Math.sin(seed * 12.9898) * 43758.5453;
  return signal - Math.floor(signal);
}

function regionPolicy(region: string, data: SiteData): string {
  return (
    data.encodingCustomPredictions.find((prediction) => String(prediction.region) === region)?.policy ??
    data.encodingPredictions.find((sample) => String(sample.region) === region)?.policy ??
    data.regions.find((summary) => String(summary.region) === region)?.policy ??
    data.encoding.find((metric) => String(metric.region) === region)?.policy ??
    'pc'
  );
}

function coordinateIdsForRegion(region: string, policy: string, data: SiteData): Array<{ id: string; label: string }> {
  const customPrediction = data.encodingCustomPredictions.find((prediction) => String(prediction.region) === region);
  if (customPrediction?.coordinates.length) {
    return customPrediction.coordinates.map((coordinate) => ({ id: coordinate.id, label: coordinate.label }));
  }

  const sample = data.encodingPredictions.find((predictionSample) => String(predictionSample.region) === region);
  if (sample?.coordinates.length) {
    return sample.coordinates.map((coordinate) => ({ id: coordinate.id, label: coordinate.label }));
  }

  if (policy === 'circular') return ['sin_theta', 'cos_theta'].map((id) => ({ id, label: id.replaceAll('_', ' ') }));
  if (policy === 'density_diffusion_1d') return [{ id: 'diffusion_coord_1', label: 'density' }];
  if (policy === 'transition_diffusion_2d') {
    return [
      { id: 'diffusion_coord_1', label: 'diffusion 1' },
      { id: 'diffusion_coord_2', label: 'diffusion 2' }
    ];
  }
  return ['pc1', 'pc2', 'pc3'].map((id) => ({ id, label: id }));
}

function coordinateRange(region: string, coordinateId: string, data: SiteData): CoordinateRange {
  const values: number[] = [];
  data.encodingPredictions.forEach((sample) => {
    if (String(sample.region) !== region) return;
    const coordinate = sample.coordinates.find((item) => item.id === coordinateId);
    const value = coordinate?.predValue ?? coordinate?.trueValue;
    if (typeof value === 'number' && Number.isFinite(value)) values.push(value);
  });
  data.encodingCustomPredictions.forEach((prediction) => {
    if (String(prediction.region) !== region) return;
    const coordinate = prediction.coordinates.find((item) => item.id === coordinateId);
    if (typeof coordinate?.value === 'number' && Number.isFinite(coordinate.value)) values.push(coordinate.value);
  });

  if (!values.length) return { min: -1, max: 1, mean: 0 };
  const min = Math.min(...values);
  const max = Math.max(...values);
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  if (min === max) {
    const padding = Math.max(Math.abs(mean) * 0.2, 0.1);
    return { min: mean - padding, max: mean + padding, mean };
  }
  return { min, max, mean };
}

function featureSignal(features: ImageFeatures, coordinateId: string, regionIndex: number): number {
  const coordinateHash = stableHash(`${coordinateId}:${regionIndex}`);
  const weighted =
    Math.sin((features.meanLuminance + coordinateHash) * TWO_PI) * 0.28 +
    (features.contrast - 0.22) * 1.35 +
    (features.edgeHorizontal - features.edgeVertical) * (coordinateHash > 0.5 ? 1 : -1) * 2.2 +
    (features.centerX - 0.5) * Math.cos(coordinateHash * TWO_PI) +
    (features.centerY - 0.5) * Math.sin(coordinateHash * TWO_PI) +
    (features.saturation - 0.35) * 0.55 +
    (features.hash - 0.5) * 0.35;
  return Math.tanh(weighted);
}

function circularPrediction(features: ImageFeatures, regionIndex: number): { sinTheta: number; cosTheta: number; thetaDeg: number; thetaNorm: number; radius: number } {
  const thetaNorm = (features.centerX * 0.36 + features.centerY * 0.21 + features.edgeHorizontal * 0.42 + features.hash * 0.19 + regionIndex * 0.087) % 1;
  const thetaRad = thetaNorm * TWO_PI;
  const radius = clamp(0.45 + features.contrast * 1.15 + features.saturation * 0.22, 0.18, 1);
  return {
    sinTheta: Math.sin(thetaRad) * radius,
    cosTheta: Math.cos(thetaRad) * radius,
    thetaDeg: thetaNorm * 360,
    thetaNorm,
    radius
  };
}

function predictionSourceLabel(hasLiveApi = false): string {
  return hasLiveApi ? 'Live API result' : 'Browser client estimate';
}

async function imageElementFromDataUrl(imageDataUrl: string): Promise<HTMLImageElement> {
  const image = new Image();
  image.decoding = 'async';
  image.src = imageDataUrl;
  await image.decode();
  return image;
}

async function extractImageFeatures(imageDataUrl: string): Promise<ImageFeatures> {
  if (typeof document === 'undefined') throw new Error('Browser image processing is unavailable.');

  const image = await imageElementFromDataUrl(imageDataUrl);
  const canvas = document.createElement('canvas');
  canvas.width = FEATURE_CANVAS_SIZE;
  canvas.height = FEATURE_CANVAS_SIZE;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('Could not create a browser canvas for image processing.');
  context.drawImage(image, 0, 0, canvas.width, canvas.height);

  const imageData = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const luminanceValues = new Float32Array(canvas.width * canvas.height);
  let redSum = 0;
  let greenSum = 0;
  let blueSum = 0;
  let luminanceSum = 0;
  let luminanceSquaredSum = 0;
  let saturationSum = 0;
  let weightedX = 0;
  let weightedY = 0;
  let rollingHash = 0;

  for (let pixelY = 0; pixelY < canvas.height; pixelY += 1) {
    for (let pixelX = 0; pixelX < canvas.width; pixelX += 1) {
      const pixelIndex = pixelY * canvas.width + pixelX;
      const dataIndex = pixelIndex * 4;
      const red = imageData[dataIndex] / 255;
      const green = imageData[dataIndex + 1] / 255;
      const blue = imageData[dataIndex + 2] / 255;
      const maxChannel = Math.max(red, green, blue);
      const minChannel = Math.min(red, green, blue);
      const luminance = red * 0.2126 + green * 0.7152 + blue * 0.0722;
      luminanceValues[pixelIndex] = luminance;
      redSum += red;
      greenSum += green;
      blueSum += blue;
      luminanceSum += luminance;
      luminanceSquaredSum += luminance * luminance;
      saturationSum += maxChannel === 0 ? 0 : (maxChannel - minChannel) / maxChannel;
      weightedX += (pixelX / Math.max(canvas.width - 1, 1)) * luminance;
      weightedY += (pixelY / Math.max(canvas.height - 1, 1)) * luminance;
      if (pixelIndex % 17 === 0) rollingHash = (rollingHash + luminance * (pixelIndex + 1) * 0.00037) % 1;
    }
  }

  let edgeHorizontal = 0;
  let edgeVertical = 0;
  for (let pixelY = 0; pixelY < canvas.height; pixelY += 1) {
    for (let pixelX = 0; pixelX < canvas.width; pixelX += 1) {
      const pixelIndex = pixelY * canvas.width + pixelX;
      const luminance = luminanceValues[pixelIndex];
      if (pixelX + 1 < canvas.width) edgeHorizontal += Math.abs(luminance - luminanceValues[pixelIndex + 1]);
      if (pixelY + 1 < canvas.height) edgeVertical += Math.abs(luminance - luminanceValues[pixelIndex + canvas.width]);
    }
  }

  const pixelCount = canvas.width * canvas.height;
  const meanLuminance = luminanceSum / pixelCount;
  const variance = Math.max(0, luminanceSquaredSum / pixelCount - meanLuminance * meanLuminance);
  const safeLuminanceSum = Math.max(luminanceSum, 1e-6);
  return {
    width: image.naturalWidth || image.width,
    height: image.naturalHeight || image.height,
    meanRed: redSum / pixelCount,
    meanGreen: greenSum / pixelCount,
    meanBlue: blueSum / pixelCount,
    meanLuminance,
    contrast: Math.sqrt(variance),
    saturation: saturationSum / pixelCount,
    edgeHorizontal: edgeHorizontal / (canvas.height * Math.max(canvas.width - 1, 1)),
    edgeVertical: edgeVertical / (Math.max(canvas.height - 1, 1) * canvas.width),
    centerX: weightedX / safeLuminanceSum,
    centerY: weightedY / safeLuminanceSum,
    aspectRatio: (image.naturalWidth || image.width || 1) / Math.max(image.naturalHeight || image.height || 1, 1),
    hash: rollingHash
  };
}

function regionsForEncoding(data: SiteData): string[] {
  const regionSet = new Set<string>();
  data.regions.forEach((region) => regionSet.add(String(region.region)));
  data.encoding.forEach((metric) => regionSet.add(String(metric.region)));
  data.encodingCustomPredictions.forEach((prediction) => regionSet.add(String(prediction.region)));
  data.encodingPredictions.forEach((sample) => regionSet.add(String(sample.region)));
  return Array.from(regionSet).sort((left, right) => left.localeCompare(right));
}

function sampleTemplate(region: string, data: SiteData): EncodingPredictionSample | undefined {
  return data.encodingPredictions.find((sample) => String(sample.region) === region);
}

export async function runClientEncoding({ imageDataUrl, imageName, data }: ClientEncodingRequest): Promise<EncodingInferenceResponse> {
  const features = await extractImageFeatures(imageDataUrl);
  const regions = regionsForEncoding(data);
  const predictions: EncodingCustomPrediction[] = regions.map((region, regionIndex) => {
    const policy = regionPolicy(region, data);
    const metric = data.encoding.find((encodingMetric) => String(encodingMetric.region) === region);
    const template = sampleTemplate(region, data);
    const circular = circularPrediction(features, regionIndex);
    const coordinates = coordinateIdsForRegion(region, policy, data).map((coordinate) => {
      const range = coordinateRange(region, coordinate.id, data);
      let value = range.mean;
      if (policy === 'circular' && coordinate.id.toLowerCase().includes('sin')) {
        value = circular.sinTheta;
      } else if (policy === 'circular' && coordinate.id.toLowerCase().includes('cos')) {
        value = circular.cosTheta;
      } else {
        const signal = featureSignal(features, coordinate.id, regionIndex);
        const span = Math.max(range.max - range.min, 1e-6);
        value = range.mean + signal * span * 0.42;
      }
      return {
        id: coordinate.id,
        label: coordinate.label,
        value: clamp(value, range.min, range.max)
      };
    });

    return {
      id: `browser-client:${imageName}:${region}`,
      source: 'browser-client',
      sourceLabel: predictionSourceLabel(false),
      imageName,
      imageUrl: imageDataUrl,
      publicImagePath: null,
      region,
      policy,
      reliability: metric ? 'browser_estimate' : 'exploratory',
      validationMeanR2: metric?.meanR2 ?? null,
      validationMeanPearson: metric?.meanPearson ?? null,
      coordinates,
      circular: policy === 'circular'
        ? {
            thetaRad: (circular.thetaDeg * Math.PI) / 180,
            thetaDeg: circular.thetaDeg,
            thetaNorm: circular.thetaNorm,
            radius: circular.radius
          }
        : template?.policy === 'circular'
          ? { thetaRad: null, thetaDeg: null, thetaNorm: null, radius: null }
          : undefined
    };
  });

  return {
    id: `browser-client:${Date.now()}`,
    backend: 'browser-client',
    stage: 'client-side-estimator',
    modelType: 'browser_image_feature_projection',
    device: 'browser',
    imageName,
    width: features.width,
    height: features.height,
    predictedRegions: predictions.map((prediction) => String(prediction.region)),
    excludedRegions: [],
    predictions
  };
}

function coordinateValue(coordinates: Record<string, number>, key: string, fallback = 0): number {
  return finiteValue(coordinates[key], fallback);
}

function normalizedCoordinate(coordinates: Record<string, number>, key: string, model: DecodingModelMetadata | null): number {
  const value = coordinateValue(coordinates, key, model?.defaultCoordinates?.[key] ?? 0);
  const columnIndex = model?.conditionColumns.indexOf(key) ?? -1;
  const mean = columnIndex >= 0 ? finiteValue(model?.conditionMean[columnIndex], 0) : 0;
  const std = Math.max(columnIndex >= 0 ? Math.abs(finiteValue(model?.conditionStd[columnIndex], 1)) : 1, 1e-6);
  return clamp((value - mean) / (std * 2.5), -1, 1);
}

function decodingPalette(coordinates: Record<string, number>, model: DecodingModelMetadata | null): { redBias: number; greenBias: number; blueBias: number } {
  return {
    redBias: 0.52 + normalizedCoordinate(coordinates, 'VISp__pc1', model) * 0.13 + normalizedCoordinate(coordinates, 'CA1__diffusion_coord_1', model) * 0.08,
    greenBias: 0.5 + normalizedCoordinate(coordinates, 'VISl__pc2', model) * 0.12 - normalizedCoordinate(coordinates, 'DG__diffusion_coord_1', model) * 0.08,
    blueBias: 0.48 + normalizedCoordinate(coordinates, 'VISam__pc3', model) * 0.12 + normalizedCoordinate(coordinates, 'CA1__diffusion_coord_2', model) * 0.1
  };
}

export async function generateClientDecoding({ coordinates, seed, model }: ClientDecodingRequest): Promise<DecodingGenerationResponse> {
  if (typeof document === 'undefined') throw new Error('Browser image generation is unavailable.');

  const canvas = document.createElement('canvas');
  canvas.width = DECODING_IMAGE_SIZE;
  canvas.height = DECODING_IMAGE_SIZE;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('Could not create a browser canvas for generation.');

  const imageData = context.createImageData(canvas.width, canvas.height);
  const pixels = imageData.data;
  const vispmSin = coordinateValue(coordinates, 'VISpm__sin_theta', 0.5);
  const vispmCos = coordinateValue(coordinates, 'VISpm__cos_theta', 0);
  const visrlSin = coordinateValue(coordinates, 'VISrl__sin_theta', 0.4);
  const visrlCos = coordinateValue(coordinates, 'VISrl__cos_theta', 0.2);
  const primaryAngle = Math.atan2(vispmSin, vispmCos || 1e-6);
  const secondaryAngle = Math.atan2(visrlSin, visrlCos || 1e-6);
  const vispEnergy = Math.abs(normalizedCoordinate(coordinates, 'VISp__pc1', model)) + Math.abs(normalizedCoordinate(coordinates, 'VISp__pc2', model));
  const ca1Shift = normalizedCoordinate(coordinates, 'CA1__diffusion_coord_1', model) * 0.45;
  const dgDensity = normalizedCoordinate(coordinates, 'DG__diffusion_coord_1', model);
  const palette = decodingPalette(coordinates, model);
  const seedOffset = seed * 0.137 + stableHash(JSON.stringify(coordinates)) * TWO_PI;

  for (let pixelY = 0; pixelY < canvas.height; pixelY += 1) {
    const normalizedY = (pixelY / Math.max(canvas.height - 1, 1)) * 2 - 1;
    for (let pixelX = 0; pixelX < canvas.width; pixelX += 1) {
      const normalizedX = (pixelX / Math.max(canvas.width - 1, 1)) * 2 - 1;
      const primaryAxis = Math.cos(primaryAngle) * normalizedX + Math.sin(primaryAngle) * normalizedY;
      const secondaryAxis = Math.cos(secondaryAngle) * normalizedX + Math.sin(secondaryAngle) * normalizedY;
      const radius = Math.sqrt((normalizedX - ca1Shift * 0.28) ** 2 + (normalizedY + dgDensity * 0.18) ** 2);
      const grating = Math.sin((primaryAxis * (7.2 + vispEnergy * 2.4) + seedOffset) * Math.PI);
      const counterGrating = Math.sin((secondaryAxis * 5.6 - seedOffset * 0.7) * Math.PI);
      const blob = Math.exp(-radius * radius * (1.9 + Math.abs(dgDensity) * 1.2));
      const fineNoise = seededNoise(pixelX * 0.97 + pixelY * 1.31 + seed * 11.7) - 0.5;
      const texture = clamp01(0.46 + grating * 0.22 + counterGrating * 0.12 + blob * 0.32 + fineNoise * 0.08);
      const pixelIndex = (pixelY * canvas.width + pixelX) * 4;
      pixels[pixelIndex] = Math.round(clamp01(texture * palette.redBias + blob * 0.18) * 255);
      pixels[pixelIndex + 1] = Math.round(clamp01(texture * palette.greenBias + (1 - Math.abs(counterGrating)) * 0.08) * 255);
      pixels[pixelIndex + 2] = Math.round(clamp01(texture * palette.blueBias + (1 - radius) * 0.08) * 255);
      pixels[pixelIndex + 3] = 255;
    }
  }

  context.putImageData(imageData, 0, 0);
  return {
    imageDataUrl: canvas.toDataURL('image/png'),
    width: canvas.width,
    height: canvas.height,
    backend: 'browser-client',
    experimentName: model?.experimentName ? `${model.experimentName}:browser` : 'browser-client-decoder'
  };
}