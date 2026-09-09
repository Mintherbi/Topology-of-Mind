import type {
  BrainUnit,
  DecodingModelMetadata,
  DecodingRegionSchema,
  EncodingCustomPrediction,
  EncodingMetric,
  EncodingPredictionSample,
  HomePointCloud,
  ProbeTrack,
  RegionSummary,
  SiteData,
  SiteManifest,
  StimulusCondition,
  TopologyRegion
} from './types';

export const REGION_COLORS: Record<string, string> = {
  VISp: '#4f7f9d',
  VISl: '#657f6d',
  VISam: '#9a7a54',
  VISpm: '#946978',
  VISrl: '#71749d',
  CA1: '#9a6259',
  DG: '#848258',
  Other: '#8b9398'
};

const regionPolicies: Array<[string, string, string[]]> = [
  ['VISp', 'pc', ['pc1', 'pc2', 'pc3']],
  ['VISl', 'pc', ['pc1', 'pc2', 'pc3']],
  ['VISam', 'pc', ['pc1', 'pc2', 'pc3']],
  ['VISpm', 'circular', ['sin_theta', 'cos_theta']],
  ['VISrl', 'circular', ['sin_theta', 'cos_theta']],
  ['CA1', 'transition_diffusion_2d', ['diffusion_coord_1', 'diffusion_coord_2']],
  ['DG', 'density_diffusion_1d', ['diffusion_coord_1']]
];

function seededNoise(index: number, salt = 0): number {
  const value = Math.sin(index * 12.9898 + salt * 78.233) * 43758.5453;
  return value - Math.floor(value);
}

function makeCloud(id: string, label: string, source: string, count: number, phase: number): HomePointCloud {
  const points = Array.from({ length: count }, (_, index) => {
    const t = (index / count) * Math.PI * 2;
    const ring = 0.7 + seededNoise(index, phase) * 0.55;
    const twist = t * (1.4 + phase * 0.1);
    return {
      x: Math.cos(twist) * ring + (seededNoise(index, phase + 2) - 0.5) * 0.26,
      y: Math.sin(twist) * ring + (seededNoise(index, phase + 4) - 0.5) * 0.26,
      z: Math.sin(t * 2.5 + phase) * 0.55 + (seededNoise(index, phase + 6) - 0.5) * 0.35,
      value: (Math.sin(t + phase) + 1) / 2,
      region: regionPolicies[index % regionPolicies.length][0]
    };
  });
  return { id, label, source, points };
}

function makeUnits(): BrainUnit[] {
  return Array.from({ length: 360 }, (_, index) => {
    const region = regionPolicies[index % regionPolicies.length][0];
    const column = index % 12;
    const depth = Math.floor(index / 12) % 30;
    const arc = (column / 12) * Math.PI * 2;
    return {
      id: `demo-unit-${index}`,
      region,
      probeId: `probe-${Math.floor(index / 60) + 1}`,
      channelId: `channel-${index}`,
      x: Math.cos(arc) * (0.35 + depth / 70) + (seededNoise(index, 1) - 0.5) * 0.08,
      y: (depth / 15) - 1,
      z: Math.sin(arc) * (0.35 + depth / 80) + (seededNoise(index, 3) - 0.5) * 0.08,
      firingRate: 1 + seededNoise(index, 7) * 18,
      snr: 1 + seededNoise(index, 9) * 3,
      quality: seededNoise(index, 11) > 0.18 ? 'good' : 'marginal'
    };
  });
}

export const fallbackManifest: SiteManifest = {
  generatedAt: 'local-demo',
  project: 'Topology of Mind',
  dataVersion: 'fallback-demo',
  assets: {},
  api: {
    mode: 'local-demo',
    baseUrl: null,
    endpoints: {
      health: '/api/health',
      encoding: '/api/encoding',
      decoding: '/api/decoding'
    }
  },
  dataset: {
    source: 'fallback-demo',
    isDemo: true,
    units: {
      sourceRowCount: 360,
      positionedCount: 360,
      exportedCount: 360,
      sampled: false,
      sampleLimit: null
    },
    stimuli: {
      count: 5,
      familyCounts: {
        natural_movie_one: 1,
        natural_scenes: 1,
        gabors: 1,
        drifting_gratings: 1,
        flashes: 1
      },
      spontaneousExcluded: true
    },
    decoding: {
      experimentName: 'conditional_vae_residual_film',
      modelDir: 'models/stage10_decoding/experiments/conditional_vae_residual_film',
      outputDir: 'outputs/stage10_decoding/conditional_vae_residual_film',
      checkpointPath: 'models/stage10_decoding/experiments/conditional_vae_residual_film/decoder_conditional_vae.pt',
      checkpointExists: false,
      configExists: false,
      metricSummaryCount: 0,
      sampleMetricCount: 0,
      artifactCount: 0,
      conditionDim: 16,
      stage: '10a_decoding_conditional_vae'
    }
  }
};

export const fallbackRegions: RegionSummary[] = regionPolicies.map(([region, policy, targetCols]) => ({
  region,
  policy,
  targetCols,
  targetDim: targetCols.length,
  validRows: 182703,
  encodableRows: 31791,
  trainRows: 25275,
  valRows: 6502,
  color: REGION_COLORS[region]
}));

export const fallbackEncoding: EncodingMetric[] = regionPolicies.map(([region, policy], index) => ({
  region,
  policy,
  nVal: 6502,
  meanR2: policy === 'transition_diffusion_2d' || policy === 'density_diffusion_1d' ? -0.03 + index * 0.006 : 0.12 + index * 0.012,
  meanPearson: 0.12 + index * 0.04,
  meanMse: 0.08 + index * 0.02,
  circularMaeDeg: policy === 'circular' ? 49 : null
}));

export const fallbackEncodingPredictions: EncodingPredictionSample[] = [
  {
    id: 'fallback:VISp:0',
    source: 'fallback-demo',
    sourceLabel: 'Fallback demo predictions',
    region: 'VISp',
    policy: 'pc',
    stimulusName: 'natural_movie_one',
    frameId: 128,
    templateFrame: 128,
    timestampS: 4.27,
    coordinates: [
      { id: 'pc1', label: 'pc1', trueValue: 0.42, predValue: 0.36, error: 0.06 },
      { id: 'pc2', label: 'pc2', trueValue: -0.55, predValue: -0.39, error: 0.16 },
      { id: 'pc3', label: 'pc3', trueValue: 0.18, predValue: 0.24, error: 0.06 }
    ]
  },
  {
    id: 'fallback:VISpm:0',
    source: 'fallback-demo',
    sourceLabel: 'Fallback demo predictions',
    region: 'VISpm',
    policy: 'circular',
    stimulusName: 'natural_scenes',
    frameId: 44,
    templateFrame: 44,
    timestampS: 8.1,
    coordinates: [
      { id: 'sin_theta', label: 'sin theta', trueValue: 0.57, predValue: 0.51, error: 0.06 },
      { id: 'cos_theta', label: 'cos theta', trueValue: -0.82, predValue: -0.63, error: 0.19 }
    ]
  }
];

export const fallbackEncodingCustomPredictions: EncodingCustomPrediction[] = [
  {
    id: 'fallback-custom:VISp',
    source: 'fallback-demo',
    sourceLabel: 'Fallback demo predictions',
    imageName: 'demo stimulus',
    region: 'VISp',
    policy: 'pc',
    reliability: 'recommended',
    validationMeanR2: 0.15,
    validationMeanPearson: 0.39,
    coordinates: [
      { id: 'pc1', label: 'pc1', value: 1.36 },
      { id: 'pc2', label: 'pc2', value: -1.4 },
      { id: 'pc3', label: 'pc3', value: 0.87 }
    ]
  },
  {
    id: 'fallback-custom:VISpm',
    source: 'fallback-demo',
    sourceLabel: 'Fallback demo predictions',
    imageName: 'demo stimulus',
    region: 'VISpm',
    policy: 'circular',
    reliability: 'recommended',
    validationMeanR2: 0.13,
    validationMeanPearson: 0.36,
    coordinates: [
      { id: 'sin_theta', label: 'sin theta', value: 0.41 },
      { id: 'cos_theta', label: 'cos theta', value: -0.03 }
    ],
    circular: { thetaDeg: 94.1, thetaNorm: 0.26, radius: 0.41 }
  }
];

export const fallbackPointClouds: HomePointCloud[] = [
  makeCloud('pca', 'PCA neural manifold', 'procedural fallback', 850, 0.2),
  makeCloud('umap', 'UMAP embedding', 'procedural fallback', 850, 1.7),
  makeCloud('topology', 'Topological coordinate field', 'procedural fallback', 850, 3.1)
];

export const fallbackStimuli: StimulusCondition[] = [
  {
    id: 'natural_movie_one',
    name: 'natural_movie_one',
    modality: 'template_frame',
    conditionId: 'movie-template',
    templateFrame: 128,
    parameters: { family: 'natural movie', duration: 0.033 }
  },
  {
    id: 'natural_scenes',
    name: 'natural_scenes',
    modality: 'template_frame',
    conditionId: 'scene-template',
    templateFrame: 44,
    parameters: { family: 'natural scene' }
  },
  {
    id: 'gabors',
    name: 'gabors',
    modality: 'parametric_render',
    conditionId: 'gabor-demo',
    parameters: { orientation: 45, spatial_frequency: 0.08, contrast: 0.8 }
  },
  {
    id: 'drifting_gratings',
    name: 'drifting_gratings',
    modality: 'parametric_render',
    conditionId: 'grating-demo',
    parameters: { orientation: 90, temporal_frequency: 2, contrast: 0.7 }
  },
  {
    id: 'flashes',
    name: 'flashes',
    modality: 'parametric_render',
    conditionId: 'flash-demo',
    parameters: { color: 1, contrast: 1 }
  }
];

export const fallbackProbeTracks: ProbeTrack[] = [];

export const fallbackTopology: TopologyRegion[] = regionPolicies.map(([region, policy], regionIndex) => ({
  region,
  policy,
  structureType: policy === 'pc' ? 'local_graph_fragments' : policy,
  nCycles: policy === 'pc' ? 20 : policy === 'circular' ? 1 : 0,
  coverage: policy === 'pc' ? 0.01 : 0.32,
  entropy: 1.2 + regionIndex * 0.18,
  points: Array.from({ length: 260 }, (_, index) => {
    const t = (index / 260) * Math.PI * 2;
    const radius = policy === 'circular' ? 0.9 : 0.45 + seededNoise(index, regionIndex) * 0.65;
    return {
      x: Math.cos(t) * radius + (seededNoise(index, regionIndex + 1) - 0.5) * 0.18,
      y: Math.sin(t * (policy === 'pc' ? 1.8 : 1)) * radius + (seededNoise(index, regionIndex + 2) - 0.5) * 0.18,
      z: Math.sin(t * 2 + regionIndex) * 0.45 + (seededNoise(index, regionIndex + 3) - 0.5) * 0.2,
      value: index / 260,
      region
    };
  })
}));

export const fallbackDecoding: DecodingRegionSchema[] = regionPolicies.map(([region, policy, targetCols]) => ({
  region,
  policy,
  dimensions: targetCols.map((target, index) => ({
    id: target,
    label: target.replaceAll('_', ' '),
    min: policy === 'circular' ? -1 : -2,
    max: policy === 'circular' ? 1 : 2,
    defaultValue: index === 0 ? 0.35 : 0
  }))
}));

const fallbackConditionSpecs: Array<[string, string, Array<[string, string, number, number, number, number]>]> = [
  ['VISpm', 'circular', [['VISpm__sin_theta', 'sin theta', -1, 1, 0.5, 0.45], ['VISpm__cos_theta', 'cos theta', -1, 1, -0.03, 0.74]]],
  ['VISrl', 'circular', [['VISrl__sin_theta', 'sin theta', -1, 1, 0.4, 0.46], ['VISrl__cos_theta', 'cos theta', -1, 1, 0.24, 0.75]]],
  ['CA1', 'transition_diffusion_2d', [['CA1__diffusion_coord_1', 'diffusion coord 1', -0.004, 0.009, 0.0026, 0.0028], ['CA1__diffusion_coord_2', 'diffusion coord 2', -0.016, 0.018, 0.0015, 0.0081]]],
  ['DG', 'density_diffusion_1d', [['DG__diffusion_coord_1', 'diffusion coord 1', -0.001, 0.0012, 0.00005, 0.00053]]],
  ['VISp', 'pc', [['VISp__pc1', 'pc1', -6.2, 7.8, 0.76, 3.5], ['VISp__pc2', 'pc2', -3.9, 1.4, -1.28, 1.33], ['VISp__pc3', 'pc3', -2, 3.7, 0.85, 1.4]]],
  ['VISl', 'pc', [['VISl__pc1', 'pc1', -2.4, 5.9, 1.74, 2.06], ['VISl__pc2', 'pc2', -2, 4.5, 1.21, 1.61], ['VISl__pc3', 'pc3', -2.2, 4.1, 0.94, 1.56]]],
  ['VISam', 'pc', [['VISam__pc1', 'pc1', -2.9, 4.9, 1, 1.93], ['VISam__pc2', 'pc2', -3.7, 2.6, -0.55, 1.57], ['VISam__pc3', 'pc3', -1.9, 2.9, 0.5, 1.22]]]
];

const fallbackConditionColumns = fallbackConditionSpecs.flatMap(([, , dimensions]) => dimensions.map(([id]) => id));
const fallbackDefaultCoordinates = Object.fromEntries(fallbackConditionSpecs.flatMap(([, , dimensions]) => dimensions.map(([id, , , , defaultValue]) => [id, defaultValue])));

export const fallbackDecodingModel: DecodingModelMetadata = {
  experimentName: 'conditional_vae_residual_film',
  stage: '10a_decoding_conditional_vae',
  modelType: 'coordinate_conditioned_vae_residual_film',
  conditionColumns: fallbackConditionColumns,
  conditionGroups: fallbackConditionSpecs.map(([region, policy, dimensions]) => ({
    region,
    policy,
    dimensions: dimensions.map(([id, label, min, max, defaultValue, std]) => ({ id, label, region, policy, min, max, defaultValue, mean: defaultValue, std }))
  })),
  conditionMean: fallbackConditionSpecs.flatMap(([, , dimensions]) => dimensions.map(([, , , , defaultValue]) => defaultValue)),
  conditionStd: fallbackConditionSpecs.flatMap(([, , dimensions]) => dimensions.map(([, , , , , std]) => std)),
  defaultCoordinates: fallbackDefaultCoordinates,
  artifacts: [],
  metricSummary: [],
  trainingHistory: [],
  sampleMetrics: [],
  comparison: [],
  warnings: ['Using fallback Stage 10a metadata until site data is exported.'],
  datasetMetadata: fallbackManifest.dataset?.decoding
};

export const fallbackSiteData: SiteData = {
  manifest: fallbackManifest,
  regions: fallbackRegions,
  encoding: fallbackEncoding,
  pointClouds: fallbackPointClouds,
  units: makeUnits(),
  probeTracks: fallbackProbeTracks,
  stimuli: fallbackStimuli,
  unitSignalTraces: [],
  topology: fallbackTopology,
  decoding: fallbackDecoding,
  decodingModel: fallbackDecodingModel,
  encodingPredictions: fallbackEncodingPredictions,
  encodingCustomPredictions: fallbackEncodingCustomPredictions
};