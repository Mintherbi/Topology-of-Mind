import { validValues, validVector, type PhotoGraph, type PhotoResearch, type Values } from './photoResearch';

export interface Control {
  ids: number[];
  position?: number;
}

export interface Prediction {
  coordinates: Values;
  predictedHz: Values;
  estimates: Record<string, { diffusion: number[]; projectionRmse: number }>;
  editBase: {
    experimentName: string;
    atlasId: string;
    domain: string;
    coordinates: Values;
    baseControls: Record<string, Control>;
  };
}

export type LocalStudy = Awaited<ReturnType<typeof connectLocal>>;

function check(condition: unknown): asserts condition {
  if (!condition) throw new Error('Incompatible local photo model');
}

function checkControl(graph: PhotoGraph, { ids, position }: Control) {
  check(ids.every(id => Number.isInteger(id) && graph.nodes[id]));
  if (ids.length === 1) return check(position === undefined);
  check(ids.length === 2 && position !== undefined && position >= 0 && position <= 1 &&
    graph.edges.some(edge => edge.fromId === Math.min(...ids) && edge.toId === Math.max(...ids)));
}

function png(value: string) {
  check(value.startsWith('data:image/png;base64,'));
  return value;
}

async function request(path: string, signal: AbortSignal, payload?: object) {
  check(import.meta.env.DEV && ['jetson', 'research'].includes(import.meta.env.MODE) &&
    ['127.0.0.1', 'localhost'].includes(window.location.hostname));
  const response = await fetch(`http://127.0.0.1:8007/api/${path}`, {
    signal, cache: 'no-store', credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer',
    ...(payload ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) } : {})
  });
  if (!response.ok) throw new Error('Local model unavailable');
  return response.json();
}

export async function connectLocal(data: PhotoResearch, signal: AbortSignal) {
  const { dataVersion, atlasId, graphRegions, model: { regions, conditionColumns: columns } } = data;
  const [model, topology] = await Promise.all([request('encoding/model', signal), request('topology/model', signal)]);
  check(model.experimentName === dataVersion && model.regions.join() === regions.join() &&
    model.conditionColumns.join() === columns.join() && model.responseWindowMs.join() === data.model.responseWindowMs.join() &&
    topology.experimentName === data.atlasExperiment && topology.baseSpace === dataVersion && topology.atlasId === atlasId &&
    topology.conditionColumns.join() === columns.join() && topology.domains.photo.enabledRegions.join() === graphRegions.join() &&
    topology.selectiveEdit.experimentName === 'selective-edit-v1' && topology.selectiveEdit.available && topology.resolution === 32);

  async function encode(imageDataUrl: string, signal: AbortSignal): Promise<Prediction> {
    const input = { imageDataUrl, imageName: 'local.png' };
    const [response, projection] = await Promise.all([
      request('encoding', signal, { ...input, includeLowConfidence: true }), request('topology/encoding', signal, input)
    ]);
    const { editBase, estimates } = projection;
    const predictedHz: Values = Object.fromEntries(response.predictions.map(
      (row: { region: string; meanRateHz: number }) => [row.region, row.meanRateHz]));
    check(response.experimentName === dataVersion && validValues(response.coordinates, columns) &&
      validValues(predictedHz, regions) && projection.experimentName === data.atlasExperiment &&
      editBase.experimentName === 'selective-edit-v1' && editBase.domain === 'photo' && editBase.atlasId === atlasId &&
      !('baseId' in editBase) && validValues(editBase.coordinates, columns) &&
      columns.every(key => Math.abs(response.coordinates[key] - editBase.coordinates[key]) < 1e-5) &&
      Object.keys(editBase.baseControls).length === graphRegions.length);
    for (const region of graphRegions) {
      checkControl(data.graphs[region], editBase.baseControls[region]);
      check(validVector(estimates[region].diffusion, 8) && Number.isFinite(estimates[region].projectionRmse));
    }
    return { coordinates: response.coordinates, predictedHz, estimates, editBase };
  }

  async function decode(coordinates: Values, signal: AbortSignal) {
    check(validValues(coordinates, columns));
    const result = await request('decoding', signal, { coordinates, samplePrior: false });
    check(result.experimentName === dataVersion && result.imageKind === 'linear_luminance_estimate');
    return png(result.imageDataUrl);
  }

  async function edit(base: number | Prediction, region: string, control: Control, lockPcs: boolean, signal: AbortSignal) {
    check(graphRegions.includes(region));
    checkControl(data.graphs[region], control);
    const origin = typeof base === 'number' ? { baseId: base } : base.editBase;
    const result = await request('topology/edit', signal, {
      ...origin, experimentName: 'selective-edit-v1', atlasId, domain: 'photo',
      lockPcs, controls: { [region]: control }, count: 1, seed: 44, steps: 32
    });
    check(result.experimentName === 'selective-edit-v1' && result.request.atlasId === atlasId &&
      result.imageKind === 'synthetic_selective_edit' && result.resolution === 32 && result.frames.length === 1 &&
      result.editedRegions.join() === region && result.request.lockPcs === lockPcs &&
      graphRegions.filter(name => name !== region).every(name => result.protectedRegions.includes(name)));
    const frame = result.frames[0];
    check(validValues(frame.coordinates, columns));
    return { image: png(frame.imageDataUrl), reference: png(frame.referenceImageDataUrl),
      proposal: png(frame.proposalImageDataUrl), coordinates: frame.coordinates as Values };
  }

  return { encode, decode, edit };
}