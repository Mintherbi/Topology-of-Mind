export type RegionKey = 'VISp' | 'VISl' | 'VISam' | 'VISpm' | 'VISrl' | 'CA1' | 'DG';

export type AppTab = 'HOME' | 'ABOUT' | 'DATASET' | 'TOPOLOGY' | 'ENCODING' | 'DECODING' | 'STUDIO';

export type RenderQuality = 'balanced' | 'high' | 'fallback';

export interface RegionSummary {
  region: RegionKey | string;
  policy: string;
  targetCols: string[];
  targetDim: number;
  validRows: number;
  encodableRows: number;
  trainRows: number;
  valRows: number;
  color: string;
}

export interface EncodingMetric {
  region: RegionKey | string;
  policy: string;
  nVal: number;
  meanR2: number | null;
  meanPearson: number | null;
  meanMse: number | null;
  circularMaeDeg?: number | null;
}

export interface EncodingCoordinatePair {
  id: string;
  label: string;
  trueValue: number | null;
  predValue: number | null;
  error: number | null;
}

export interface EncodingPredictionSample {
  id: string;
  source: string;
  sourceLabel: string;
  region: RegionKey | string;
  policy: string;
  stimulusName?: string | number | null;
  stimulusId?: string | number | null;
  stimulusConditionId?: string | number | null;
  inputModality?: string | number | null;
  frameId?: string | number | null;
  templateFrame?: string | number | null;
  repeatIndex?: string | number | null;
  timestampS?: number | null;
  imageUrl?: string | null;
  publicImagePath?: string | null;
  coordinates: EncodingCoordinatePair[];
}

export interface EncodingCoordinateValue {
  id: string;
  label: string;
  value: number;
}

export interface EncodingCustomPrediction {
  id: string;
  source: string;
  sourceLabel: string;
  imageName: string;
  imagePath?: string | null;
  imageUrl?: string | null;
  publicImagePath?: string | null;
  region: RegionKey | string;
  policy: string;
  reliability?: string | null;
  validationMeanR2?: number | null;
  validationMeanPearson?: number | null;
  coordinates: EncodingCoordinateValue[];
  circular?: {
    thetaRad?: number | null;
    thetaDeg?: number | null;
    thetaNorm?: number | null;
    radius?: number | null;
  };
}

export interface EncodingInferenceResponse {
  id: string;
  backend: string;
  stage: string;
  modelType: string;
  device: string;
  imageName: string;
  width: number;
  height: number;
  predictedRegions: string[];
  excludedRegions: string[];
  predictions: EncodingCustomPrediction[];
}

export interface Point3D {
  x: number;
  y: number;
  z: number;
  value?: number;
  region?: string;
  label?: string;
}

export interface TopologyFrame extends Point3D {
  time?: number;
  signal?: number;
  signals?: number[];
}

export interface HomePointCloud {
  id: string;
  label: string;
  source: string;
  points: Point3D[];
}

export interface BrainUnit {
  id: string;
  region: string;
  probeId?: string;
  channelId?: string;
  x: number;
  y: number;
  z: number;
  firingRate: number;
  snr?: number | null;
  quality?: string | null;
}

export interface ProbeTrackPoint extends Point3D {
  depth?: number | null;
  localIndex?: number | null;
  channelCount?: number;
}

export interface ProbeTrack {
  id: string;
  name?: string | null;
  sessionId?: string | number | null;
  phase?: string | null;
  samplingRate?: number | null;
  hasLfpData?: boolean | null;
  channelCount?: number;
  regions?: string[];
  points: ProbeTrackPoint[];
}

export interface StimulusCondition {
  id: string;
  name: string;
  modality: string;
  conditionId?: string;
  templateFrame?: number | null;
  parameters: Record<string, string | number | null>;
  sourcePath?: string;
  imageUrl?: string;
}

export interface UnitSignalSeries {
  unitId: string;
  region: string;
  label?: string | null;
  values: number[];
  meanRate?: number | null;
  peakRate?: number | null;
  source?: string | null;
}

export interface UnitSignalTrace {
  id: string;
  stimulusId: string;
  stimulusName: string;
  conditionId?: string | null;
  templateFrame?: number | null;
  durationSeconds: number;
  sampleRateHz: number;
  timeValues: number[];
  units: UnitSignalSeries[];
}

export interface TopologyRegion {
  region: string;
  policy: string;
  structureType?: string;
  nCycles?: number | null;
  coverage?: number | null;
  entropy?: number | null;
  points: Point3D[];
  trajectory?: TopologyFrame[];
}

export interface DecodingDimension {
  id: string;
  label: string;
  min: number;
  max: number;
  defaultValue: number;
}

export interface DecodingRegionSchema {
  region: string;
  policy: string;
  dimensions: DecodingDimension[];
}

export interface DecodingConditionDimension extends DecodingDimension {
  region: string;
  policy: string;
  mean?: number | null;
  std?: number | null;
}

export interface DecodingConditionGroup {
  region: string;
  policy: string;
  dimensions: DecodingConditionDimension[];
}

export interface DecodingResultArtifact {
  id: string;
  category: 'generated' | 'reconstruction' | 'training' | string;
  label: string;
  url: string;
  sourcePath?: string | null;
  publicPath?: string | null;
}

export interface DecodingMetricSummary {
  group?: string | null;
  group_type?: string | null;
  metric_scope?: string | null;
  mse?: number | null;
  mae?: number | null;
  psnr?: number | null;
  [key: string]: string | number | null | undefined;
}

export interface DecodingTrainingHistoryRow {
  scope?: string | null;
  epoch?: number | null;
  train_loss?: number | null;
  val_loss?: number | null;
  val_l1?: number | null;
  val_mse?: number | null;
  lr?: number | null;
  [key: string]: string | number | null | undefined;
}

export interface DecodingGenerationResponse {
  imageDataUrl: string;
  width: number;
  height: number;
  backend: string;
  experimentName: string;
}

export interface DecodingModelMetadata {
  experimentName: string;
  stage: string;
  modelType: string;
  conditionColumns: string[];
  conditionGroups: DecodingConditionGroup[];
  conditionMean: number[];
  conditionStd: number[];
  defaultCoordinates: Record<string, number>;
  artifacts: DecodingResultArtifact[];
  metricSummary: DecodingMetricSummary[];
  trainingHistory: DecodingTrainingHistoryRow[];
  sampleMetrics: DecodingMetricSummary[];
  comparison: DecodingMetricSummary[];
  warnings: string[];
  datasetMetadata?: {
    experimentName?: string;
    modelDir?: string | null;
    outputDir?: string | null;
    checkpointPath?: string | null;
    checkpointExists?: boolean;
    configExists?: boolean;
    metricSummaryCount?: number;
    sampleMetricCount?: number;
    artifactCount?: number;
    conditionDim?: number;
    stage?: string;
    decoderCheckpointPath?: string | null;
    decoderConfigPath?: string | null;
  };
}

export interface SiteManifest {
  generatedAt: string;
  project: string;
  dataVersion: string;
  assets: Record<string, string>;
  api: {
    mode: 'local-demo' | 'jetson-api';
    baseUrl: string | null;
    endpoints: Record<string, string>;
  };
  dataset?: {
    source?: string;
    isDemo?: boolean;
    units?: {
      sourceRowCount?: number;
      positionedCount?: number;
      exportedCount?: number;
      sampled?: boolean;
      sampleLimit?: number | null;
    };
    probeTracks?: {
      sourceChannelCount?: number;
      positionedChannelCount?: number;
      exportedTrackCount?: number;
      exportedPointCount?: number;
      maxPointsPerProbe?: number;
    };
    stimuli?: {
      count?: number;
      familyCounts?: Record<string, number>;
      spontaneousExcluded?: boolean;
      assets?: {
        copiedCount?: number;
        publicRoot?: string;
        paths?: string[];
      };
    };
    signals?: {
      source?: string;
      traceCount?: number;
      unitSeriesCount?: number;
      sampleRateHz?: number;
      maxUnitsPerRegion?: number;
      maxSamplesPerTrace?: number;
    };
    brainModel?: {
      source?: string;
      publicPath?: string;
      attribution?: string;
      downloadScript?: string;
      structures?: string[];
    };
    encoding?: {
      source?: string;
      label?: string;
      kind?: string;
      modelDir?: string | null;
      predictionDir?: string | null;
      customPredictionDir?: string | null;
      preferredExperiment?: string;
      preferredExperimentAvailable?: boolean;
      validationSampleCount?: number;
      customPredictionCount?: number;
    };
    decoding?: {
      experimentName?: string;
      modelDir?: string | null;
      outputDir?: string | null;
      checkpointPath?: string | null;
      checkpointExists?: boolean;
      configExists?: boolean;
      metricSummaryCount?: number;
      sampleMetricCount?: number;
      artifactCount?: number;
      conditionDim?: number;
      stage?: string;
      decoderCheckpointPath?: string | null;
      decoderConfigPath?: string | null;
    };
  };
}

export interface SiteData {
  manifest: SiteManifest | null;
  regions: RegionSummary[];
  encoding: EncodingMetric[];
  pointClouds: HomePointCloud[];
  units: BrainUnit[];
  probeTracks: ProbeTrack[];
  stimuli: StimulusCondition[];
  unitSignalTraces: UnitSignalTrace[];
  topology: TopologyRegion[];
  decoding: DecodingRegionSchema[];
  decodingModel: DecodingModelMetadata | null;
  encodingPredictions: EncodingPredictionSample[];
  encodingCustomPredictions: EncodingCustomPrediction[];
}