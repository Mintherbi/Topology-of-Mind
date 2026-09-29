import { useEffect, useMemo, useState } from 'react';
import DecodingCoordinateSelector from '../components/DecodingCoordinateSelector';
import { generateClientDecoding } from '../clientInference';
import { getApiBaseUrl, getPublicAssetUrl } from '../dataClient';
import { REGION_COLORS } from '../fallbackData';
import type {
  DecodingConditionDimension,
  DecodingConditionGroup,
  DecodingGenerationResponse,
  DecodingModelMetadata,
  DecodingRegionSchema,
  SiteData
} from '../types';

interface DecodingPageProps {
  data: SiteData;
}

function groupsFromSchema(schema: DecodingRegionSchema[]): DecodingConditionGroup[] {
  return schema.map((regionSchema) => ({
    region: regionSchema.region,
    policy: regionSchema.policy,
    dimensions: regionSchema.dimensions.map((dimension) => ({
      ...dimension,
      id: dimension.id.includes('__') ? dimension.id : `${regionSchema.region}__${dimension.id}`,
      region: regionSchema.region,
      policy: regionSchema.policy
    }))
  }));
}

function makeInitialValues(model: DecodingModelMetadata | null, groups: DecodingConditionGroup[]): Record<string, number> {
  const modelDefaults = model?.defaultCoordinates ?? {};
  const values = Object.fromEntries(groups.flatMap((group) => group.dimensions.map((dimension) => [dimension.id, dimension.defaultValue])));
  for (const column of model?.conditionColumns ?? []) {
    values[column] = modelDefaults[column] ?? values[column] ?? 0;
  }
  return values;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function dimensionPrecision(dimension: DecodingConditionDimension): number {
  return Math.abs(dimension.max - dimension.min) < 0.05 ? 5 : 2;
}

function formatNumber(value: number | null | undefined, digits = 3, suffix = ''): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'n/a';
  return `${value.toFixed(digits)}${suffix}`;
}

export default function DecodingPage({ data }: DecodingPageProps) {
  const model = data.decodingModel;
  const apiBaseUrl = getApiBaseUrl(data.manifest);
  const groups = useMemo(
    () => (model?.conditionGroups?.length ? model.conditionGroups : groupsFromSchema(data.decoding)),
    [data.decoding, model]
  );
  const [selectedRegion, setSelectedRegion] = useState(groups[0]?.region ?? 'VISpm');
  const [values, setValues] = useState<Record<string, number>>(() => makeInitialValues(model, groups));
  const [generationSeed, setGenerationSeed] = useState(1);
  const [isGenerating, setIsGenerating] = useState(false);
  const [generationError, setGenerationError] = useState<string | null>(null);
  const [liveImage, setLiveImage] = useState<DecodingGenerationResponse | null>(null);
  const selectedGroup = groups.find((group) => group.region === selectedRegion) ?? groups[0];
  const artifacts = model?.artifacts ?? [];
  const isStage10b = model?.stage?.includes('10b') ?? false;
  const displayStageName = isStage10b ? 'Stage 10b latent diffusion' : 'Stage 10a cVAE';
  const generationModeLabel = apiBaseUrl ? `API ${apiBaseUrl}` : 'Browser compute';

  const defaultArtifact = useMemo(() => {
    return (
      artifacts.find((artifact) => artifact.id.includes('example_val_sample_00000')) ??
      artifacts.find((artifact) => artifact.category === 'generated') ??
      artifacts[0]
    );
  }, [artifacts]);
  const previewUrl = liveImage?.imageDataUrl ?? getPublicAssetUrl(defaultArtifact?.url ?? defaultArtifact?.publicPath) ?? null;

  useEffect(() => {
    if (!groups.some((group) => group.region === selectedRegion)) {
      setSelectedRegion(groups[0]?.region ?? 'VISpm');
    }
  }, [groups, selectedRegion]);

  useEffect(() => {
    setValues(makeInitialValues(model, groups));
  }, [groups, model]);

  const fullCoordinateValues = useMemo(() => {
    const columns = model?.conditionColumns?.length ? model.conditionColumns : groups.flatMap((group) => group.dimensions.map((dimension) => dimension.id));
    return Object.fromEntries(columns.map((column) => [column, values[column] ?? model?.defaultCoordinates?.[column] ?? 0]));
  }, [groups, model, values]);

  const updateGroupValues = (group: DecodingConditionGroup, updates: Record<string, number>) => {
    setSelectedRegion(group.region);
    setLiveImage(null);
    setValues((current) => {
      const next = { ...current };
      group.dimensions.forEach((dimension) => {
        const nextValue = updates[dimension.id];
        if (typeof nextValue === 'number' && Number.isFinite(nextValue)) {
          next[dimension.id] = clamp(nextValue, dimension.min, dimension.max);
        }
      });
      return next;
    });
  };

  const resetValues = () => {
    setValues(makeInitialValues(model, groups));
    setLiveImage(null);
    setGenerationError(null);
    setGenerationSeed(1);
  };

  const handleGenerate = async () => {
    setIsGenerating(true);
    setGenerationError(null);
    try {
      if (!apiBaseUrl) {
        const result = await generateClientDecoding({ coordinates: fullCoordinateValues, seed: generationSeed, model });
        setLiveImage(result);
        setGenerationSeed((seed) => seed + 1);
        return;
      }

      const response = await fetch(`${apiBaseUrl}/api/decoding`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ coordinates: fullCoordinateValues, samplePrior: false, seed: generationSeed })
      });
      if (!response.ok) {
        let message = `Generation failed with HTTP ${response.status}`;
        try {
          const body = (await response.json()) as { detail?: string };
          if (body.detail) message = body.detail;
        } catch {
          // Keep the HTTP status message.
        }
        throw new Error(message);
      }
      const result = (await response.json()) as DecodingGenerationResponse;
      setLiveImage(result);
      setGenerationSeed((seed) => seed + 1);
    } catch (error) {
      if (error instanceof TypeError && apiBaseUrl) {
        try {
          const result = await generateClientDecoding({ coordinates: fullCoordinateValues, seed: generationSeed, model });
          setLiveImage(result);
          setGenerationSeed((seed) => seed + 1);
          return;
        } catch (fallbackError) {
          setGenerationError(fallbackError instanceof Error ? fallbackError.message : 'Browser generation failed.');
          return;
        }
      }
      setGenerationError(error instanceof Error ? error.message : 'Generation failed.');
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <section className="page-content decoding-page" data-scroll-container="decoding">
      <div className="section-heading compact tab-stage-heading">
        <p className="eyebrow">Coordinate to image</p>
        <h1>Decoding</h1>
        <p>{displayStageName} results from the trained all-region coordinate decoder.</p>
      </div>

      <div className="generated-panel decoding-stage-preview">
        <div className="generated-image decoding-generated-image">
          {previewUrl ? (
            <img src={previewUrl} alt={liveImage ? 'Live generated decoding result' : defaultArtifact?.label ?? 'Stage decoding artifact'} />
          ) : (
            <span>Decoding export pending</span>
          )}
        </div>
      </div>

      <aside className="decoding-info-overlay" aria-label="Decoding vector summary">
        <div className="decoding-info-content">
          <div className="panel-title">
            <span>16D condition vector</span>
          </div>
          <label className="field-label decoding-seed-field">
            Seed
            <input type="number" value={generationSeed} min={0} onChange={(event) => setGenerationSeed(Number(event.target.value) || 0)} />
          </label>
          <div className="decoding-vector-summary">
            <span>{selectedGroup?.policy?.replaceAll('_', ' ') ?? 'coordinate group'}</span>
            <strong>{selectedGroup?.dimensions.length ?? 0} dimensions focused</strong>
          </div>
          <div className="decoding-info-list" aria-label="Condition vector region values">
            {groups.map((group) => (
              <div key={group.region} className={`decoding-info-row ${group.region === selectedRegion ? 'active' : ''}`}>
                <strong>{group.region}</strong>
                <span>{group.dimensions.map((dimension) => formatNumber(values[dimension.id] ?? dimension.defaultValue, dimensionPrecision(dimension) > 2 ? 4 : 1)).join(' · ')}</span>
              </div>
            ))}
          </div>
          <div className="generated-controls decoding-live-controls decoding-control-actions">
            <button className="primary-action" onClick={handleGenerate} disabled={isGenerating}>
              <span>{isGenerating ? 'Generating' : 'Generate'}</span>
            </button>
            <button className="secondary-action" onClick={resetValues}>
              <span>Reset</span>
            </button>
            <span>{generationModeLabel}</span>
            {generationError ? (
              <span className="decoding-inline-error" role="alert">
                {generationError}
              </span>
            ) : null}
          </div>
        </div>
      </aside>

      <section className="decoding-topology-atlas" aria-label="Topology region controls">
        <div className="decoding-topology-rail">
          {groups.map((group) => {
            const region = group.region;
            const topology = data.topology.find((item) => item.region === region);
            const color = REGION_COLORS[region] ?? REGION_COLORS.Other;
            return (
              <article className={`decoding-topology-region-card ${region === selectedRegion ? 'active' : ''}`} key={region}>
                <div className="decoding-topology-region-meta">
                  <div className="decoding-topology-card-header">
                    <span className="region-dot" style={{ backgroundColor: color }} />
                    <strong>{region}</strong>
                    <small>{group.policy.replaceAll('_', ' ')}</small>
                  </div>
                </div>
                <DecodingCoordinateSelector
                  group={group}
                  values={values}
                  points={topology?.points ?? []}
                  trajectory={topology?.trajectory ?? []}
                  color={color}
                  onChange={(updates) => updateGroupValues(group, updates)}
                />
              </article>
            );
          })}
        </div>
      </section>
    </section>
  );
}
