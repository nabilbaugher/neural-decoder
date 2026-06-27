import { AnimatePresence, motion } from 'framer-motion'
import type { ReactNode } from 'react'
import { useDeferredValue, useEffect, useState, useTransition } from 'react'
import './App.css'

type Histogram = {
  centers: number[]
  counts: number[]
}

type TrialTimes = {
  start: number | null
  targetOn: number | null
  goCue: number | null
  moveOnset: number | null
  end: number | null
}

type Trial = {
  trialId: number
  split: string
  condition: string
  trialType: number
  trialVersion: number
  mazeId: number
  numTargets: number
  numBarriers: number
  activeTarget: number
  target: [number | null, number | null]
  reachAngle: number
  delayMs: number
  rtMs: number
  timesMs: TrialTimes
  targets: [number | null, number | null][]
  barriers: [number | null, number | null, number | null, number | null][]
  trajectory: [number | null, number | null][]
  speed: Array<number | null>
  populationRate: Array<number | null>
}

type ConditionSummary = {
  id: string
  count: number
  target: [number | null, number | null]
  reachAngle: number
  meanTrajectory: [number | null, number | null][]
  meanSpeed: Array<number | null>
  meanPopulationRate: Array<number | null>
}

type NeuralTrajectory = {
  condition: string
  points: [number | null, number | null, number | null][]
}

type UnitSummary = {
  unitId: string
  region: string
  heldout: boolean
  meanRateHz: number | null
  movementModulationHz: number | null
  electrodeIds: number[]
}

type FeaturedUnit = {
  unitId: string
  region: string
  heldout: boolean
  meanRateHz: number | null
  movementModulationHz: number | null
  psthByCondition: Record<string, Array<number | null>>
}

type ExplorerData = {
  meta: {
    sessionName: string
    sourcePath: string
    binWidthMs: number
    durationS: number
    trialCount: number
    unitCount: number
    signalFields: string[]
    splitCounts: Record<string, number>
    trialVersionCounts: Record<string, number>
    regionCounts: Record<string, number>
    heldoutCounts: Record<string, number>
    topConditions: Array<{ id: string; count: number }>
    caveats: string[]
  }
  overview: {
    reactionTimeHistogram: Histogram
    delayHistogram: Histogram
    firingRateHistogram: Histogram
    meanSpeed: Array<number | null>
    meanPopulationRate: Array<number | null>
    meanM1Rate: Array<number | null>
    meanPMdRate: Array<number | null>
    spikeOffsetsMs: number[]
    trajectoryOffsetsMs: number[]
  }
  conditions: {
    selectedConditionIds: string[]
    summaries: ConditionSummary[]
    neuralTrajectories: NeuralTrajectory[]
    zeroIndex: number
  }
  units: {
    all: UnitSummary[]
    featured: FeaturedUnit[]
  }
  trials: Trial[]
}

type DecoderExample = {
  slot: string
  trialId: number
  condition: string
  rmse: number | null
  truth: [number | null, number | null][]
  prediction: [number | null, number | null][]
}

type DecoderCondition = {
  condition: string
  count: number
  rmse: number | null
  r2: number | null
  truth: [number | null, number | null][]
  prediction: [number | null, number | null][]
}

type DecoderRun = {
  runId: string
  createdAt: string
  decoder: {
    id: string
    label: string
    ref: string
    config: Record<string, unknown>
  }
  task: {
    target_name: string
    align_field: string
    bin_width_ms: number
    window_ms: [number, number]
    held_in_only: boolean
  }
  dataset: {
    nTrainTrials: number
    nValTrials: number
    nTestTrials: number
    nUnits: number
    offsetsMs: number[]
  }
  metrics: {
    rmse: number | null
    r2: number | null
    stepRmse: number | null
    stepR2: number | null
    endpointRmse: number | null
    endpointDistance: number | null
    rmseX: number | null
    rmseY: number | null
    stepRmseX: number | null
    stepRmseY: number | null
    stepR2X: number | null
    stepR2Y: number | null
  }
  timing: {
    fitSeconds: number | null
    predictValSeconds: number | null
    predictTestSeconds: number | null
  }
  examples: DecoderExample[]
  conditions: DecoderCondition[]
}

type DecoderRunsData = {
  generatedAt: string
  runs: DecoderRun[]
}

type WorkspaceView = 'trajectory' | 'conditions' | 'decoders' | 'units' | 'session'

type Series = {
  label: string
  color: string
  values: Array<number | null>
  dashed?: boolean
}

const panelMotion = {
  hidden: { opacity: 0, y: 18 },
  show: { opacity: 1, y: 0 },
}

function formatCompact(value: number | null | undefined) {
  if (value == null || Number.isNaN(value)) {
    return 'n/a'
  }

  return new Intl.NumberFormat('en-US', {
    notation: value >= 1000 ? 'compact' : 'standard',
    maximumFractionDigits: value >= 100 ? 0 : 1,
  }).format(value)
}

function formatMs(value: number | null | undefined) {
  if (value == null) {
    return 'n/a'
  }

  return `${Math.round(value)} ms`
}

function formatRunTime(value: string) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) {
    return value
  }

  return new Intl.DateTimeFormat('en-US', {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  }).format(date)
}

function scoreRun(run: DecoderRun) {
  const stepR2 = run.metrics.stepR2
  if (stepR2 != null && Number.isFinite(stepR2)) {
    return { primary: 0, value: -stepR2 }
  }

  const rmse = run.metrics.rmse
  if (rmse != null && Number.isFinite(rmse)) {
    return { primary: 1, value: rmse }
  }

  return { primary: 2, value: Number.POSITIVE_INFINITY }
}

function sortDecoderRuns(runs: DecoderRun[]) {
  return [...runs].sort((left, right) => {
    const leftScore = scoreRun(left)
    const rightScore = scoreRun(right)
    if (leftScore.primary !== rightScore.primary) {
      return leftScore.primary - rightScore.primary
    }
    if (leftScore.value !== rightScore.value) {
      return leftScore.value - rightScore.value
    }
    return right.createdAt.localeCompare(left.createdAt)
  })
}

function conditionColor(angle: number, alpha = 1) {
  const hue = ((angle * 180) / Math.PI + 360) % 360
  return `hsla(${Math.round(hue)}, 70%, 58%, ${alpha})`
}

function closestIndex(offsets: number[], value: number) {
  let bestIndex = 0
  let bestDistance = Infinity

  offsets.forEach((offset, index) => {
    const distance = Math.abs(offset - value)
    if (distance < bestDistance) {
      bestIndex = index
      bestDistance = distance
    }
  })

  return bestIndex
}

function numericExtent(collections: Array<Array<number | null>>) {
  let min = Number.POSITIVE_INFINITY
  let max = Number.NEGATIVE_INFINITY

  collections.forEach((values) => {
    values.forEach((value) => {
      if (value == null || Number.isNaN(value)) {
        return
      }
      min = Math.min(min, value)
      max = Math.max(max, value)
    })
  })

  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return { min: 0, max: 1 }
  }

  if (min === max) {
    return { min: min - 1, max: max + 1 }
  }

  const padding = (max - min) * 0.08
  return { min: min - padding, max: max + padding }
}

function pointExtent(points: Array<[number | null, number | null]>) {
  const xs = points.map((point) => point[0]).filter((value): value is number => value != null)
  const ys = points.map((point) => point[1]).filter((value): value is number => value != null)

  const fallback = { minX: -160, maxX: 160, minY: -160, maxY: 160 }
  if (!xs.length || !ys.length) {
    return fallback
  }

  const minX = Math.min(...xs)
  const maxX = Math.max(...xs)
  const minY = Math.min(...ys)
  const maxY = Math.max(...ys)

  // Use EQUAL padding to preserve aspect ratio
  const rangeX = maxX - minX
  const rangeY = maxY - minY
  const maxRange = Math.max(rangeX, rangeY)
  const pad = Math.max(18, maxRange * 0.12)

  // Center the smaller dimension
  const centerX = (minX + maxX) / 2
  const centerY = (minY + maxY) / 2
  const halfSpan = (maxRange + pad * 2) / 2

  return {
    minX: centerX - halfSpan,
    maxX: centerX + halfSpan,
    minY: centerY - halfSpan,
    maxY: centerY + halfSpan,
  }
}

type SpatialProjection = {
  minX: number
  minY: number
  scale: number
  offsetX: number
  offsetY: number
  width: number
  height: number
}

function spatialProjection(
  points: Array<[number | null, number | null]>,
  width: number,
  height: number,
  padding = 18,
): SpatialProjection {
  const base = pointExtent(points)
  const spanX = base.maxX - base.minX || 1
  const spanY = base.maxY - base.minY || 1
  const scale = Math.min((width - padding * 2) / spanX, (height - padding * 2) / spanY)
  const usedWidth = spanX * scale
  const usedHeight = spanY * scale

  return {
    minX: base.minX,
    minY: base.minY,
    scale,
    offsetX: (width - usedWidth) / 2,
    offsetY: (height - usedHeight) / 2,
    width,
    height,
  }
}

function linePath(
  offsets: number[],
  values: Array<number | null>,
  width: number,
  height: number,
  minValue: number,
  maxValue: number,
) {
  const minOffset = offsets[0] ?? 0
  const maxOffset = offsets[offsets.length - 1] ?? 1
  const span = maxOffset - minOffset || 1
  const valueSpan = maxValue - minValue || 1

  const points = offsets.flatMap((offset, index) => {
    const value = values[index]
    if (value == null || Number.isNaN(value)) {
      return []
    }

    const x = ((offset - minOffset) / span) * width
    const y = height - ((value - minValue) / valueSpan) * height
    return [[x, y]]
  })

  return points
    .map(([x, y], index) => `${index === 0 ? 'M' : 'L'} ${x.toFixed(2)} ${y.toFixed(2)}`)
    .join(' ')
}

function trajectoryPath(
  points: Array<[number | null, number | null]>,
  width: number,
  height: number,
  extent: ReturnType<typeof pointExtent>,
) {
  const spanX = extent.maxX - extent.minX || 1
  const spanY = extent.maxY - extent.minY || 1

  const pathPoints = points.flatMap(([x, y]) => {
    if (x == null || y == null) {
      return []
    }

    const px = ((x - extent.minX) / spanX) * width
    const py = height - ((y - extent.minY) / spanY) * height
    return [[px, py]]
  })

  return pathPoints
    .map(([x, y], index) => `${index === 0 ? 'M' : 'L'} ${x.toFixed(2)} ${y.toFixed(2)}`)
    .join(' ')
}

function projectTrajectoryPoints(
  points: Array<[number | null, number | null]>,
  width: number,
  height: number,
  extent: ReturnType<typeof pointExtent>,
) {
  const spanX = extent.maxX - extent.minX || 1
  const spanY = extent.maxY - extent.minY || 1
  const projected: Array<{ x: number; y: number } | null> = []

  for (const [x, y] of points) {
    if (x == null || y == null) {
      projected.push(null)
      continue
    }

    projected.push({
      x: ((x - extent.minX) / spanX) * width,
      y: height - ((y - extent.minY) / spanY) * height,
    })
  }

  return projected
}

function trajectorySegments(
  points: Array<[number | null, number | null]>,
  width: number,
  height: number,
  extent: ReturnType<typeof pointExtent>,
) {
  const projected = projectTrajectoryPoints(points, width, height, extent)
  const segments: Array<{ x1: number; y1: number; x2: number; y2: number; progress: number }> = []
  let previous: { x: number; y: number } | null = null

  for (const point of projected) {
    if (point == null) {
      previous = null
      continue
    }

    if (previous) {
      segments.push({
        x1: previous.x,
        y1: previous.y,
        x2: point.x,
        y2: point.y,
        progress: 0,
      })
    }

    previous = point
  }

  return segments.map((segment, index) => ({
    ...segment,
    progress: segments.length <= 1 ? 1 : index / (segments.length - 1),
  }))
}

function spatialPath(points: Array<[number | null, number | null]>, projection: SpatialProjection) {
  const pathPoints = points.flatMap(([x, y]) => {
    if (x == null || y == null) {
      return []
    }

    const px = projection.offsetX + (x - projection.minX) * projection.scale
    const py =
      projection.height - (projection.offsetY + (y - projection.minY) * projection.scale)
    return [[px, py]]
  })

  return pathPoints
    .map(([x, y], index) => `${index === 0 ? 'M' : 'L'} ${x.toFixed(2)} ${y.toFixed(2)}`)
    .join(' ')
}

function projectPoint(
  point: [number | null, number | null],
  width: number,
  height: number,
  extent: ReturnType<typeof pointExtent>,
) {
  const [x, y] = point
  if (x == null || y == null) {
    return null
  }

  const spanX = extent.maxX - extent.minX || 1
  const spanY = extent.maxY - extent.minY || 1
  return {
    x: ((x - extent.minX) / spanX) * width,
    y: height - ((y - extent.minY) / spanY) * height,
  }
}

function projectSpatialPoint(point: [number | null, number | null], projection: SpatialProjection) {
  const [x, y] = point
  if (x == null || y == null) {
    return null
  }

  return {
    x: projection.offsetX + (x - projection.minX) * projection.scale,
    y: projection.height - (projection.offsetY + (y - projection.minY) * projection.scale),
  }
}

function StatBlock({
  label,
  value,
  tone = 'default',
}: {
  label: string
  value: string
  tone?: 'default' | 'accent'
}) {
  return (
    <div className={`stat-block ${tone === 'accent' ? 'accent' : ''}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}

function Panel({
  title,
  eyebrow,
  children,
  className = '',
}: {
  title: string
  eyebrow?: string
  children: ReactNode
  className?: string
}) {
  return (
    <motion.section
      className={`panel ${className}`}
      variants={panelMotion}
      initial="hidden"
      animate="show"
      transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="panel-head">
        {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
        <h2>{title}</h2>
      </div>
      {children}
    </motion.section>
  )
}

function HistogramPlot({
  histogram,
  accentIndex,
  valueSuffix = '',
}: {
  histogram: Histogram
  accentIndex: number
  valueSuffix?: string
}) {
  const maxCount = Math.max(...histogram.counts, 1)

  return (
    <div className="histogram">
      {histogram.counts.map((count, index) => (
        <div className="histogram-bar" key={`${histogram.centers[index]}-${count}`}>
          <div
            className={`histogram-bar-fill ${index === accentIndex ? 'accent' : ''}`}
            style={{ height: `${(count / maxCount) * 100}%` }}
          />
        </div>
      ))}
      <div className="histogram-axis">
        <span>{formatCompact(histogram.centers[0]) + valueSuffix}</span>
        <span>{formatCompact(histogram.centers[accentIndex]) + valueSuffix}</span>
        <span>
          {formatCompact(histogram.centers[histogram.centers.length - 1]) + valueSuffix}
        </span>
      </div>
    </div>
  )
}

function LinePlot({
  offsets,
  series,
  markerOffset,
  markerLabel,
}: {
  offsets: number[]
  series: Series[]
  markerOffset: number
  markerLabel: string
}) {
  const width = 760
  const height = 220
  const extent = numericExtent(series.map((item) => item.values))
  const markerIndex = closestIndex(offsets, markerOffset)
  const markerX =
    ((offsets[markerIndex] - offsets[0]) / ((offsets[offsets.length - 1] ?? 1) - offsets[0])) *
    width
  const zeroIndex = closestIndex(offsets, 0)
  const zeroX =
    ((offsets[zeroIndex] - offsets[0]) / ((offsets[offsets.length - 1] ?? 1) - offsets[0])) * width

  return (
    <div className="line-plot">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={markerLabel}>
        {[0.2, 0.4, 0.6, 0.8].map((fraction) => (
          <line
            key={fraction}
            x1="0"
            x2={width}
            y1={height * fraction}
            y2={height * fraction}
            className="plot-grid"
          />
        ))}
        <line x1={zeroX} x2={zeroX} y1="0" y2={height} className="plot-zero" />
        <line x1={markerX} x2={markerX} y1="0" y2={height} className="plot-marker" />
        {series.map((item) => (
          <path
            key={item.label}
            d={linePath(offsets, item.values, width, height, extent.min, extent.max)}
            fill="none"
            stroke={item.color}
            strokeWidth={item.label.includes('selected') ? 3.3 : 2}
            strokeDasharray={item.dashed ? '7 7' : undefined}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        ))}
      </svg>
      <div className="line-legend">
        {series.map((item) => (
          <div key={item.label}>
            <span className="legend-swatch" style={{ background: item.color }} />
            <span>{item.label}</span>
          </div>
        ))}
      </div>
      <div className="line-axis">
        <span>{offsets[0]} ms</span>
        <strong>{markerLabel}</strong>
        <span>{offsets[offsets.length - 1]} ms</span>
      </div>
    </div>
  )
}

function MazePlot({
  trial,
  scrubIndex,
  trajectoryOffsets,
}: {
  trial: Trial
  scrubIndex: number
  trajectoryOffsets: number[]
}) {
  const width = 520
  const height = 420
  const projection = spatialProjection(
    [
      ...trial.trajectory,
      ...trial.targets,
      ...trial.barriers.flatMap((barrier) => {
        const [cx, cy, halfWidth, halfHeight] = barrier
        if (cx == null || cy == null || halfWidth == null || halfHeight == null) {
          return []
        }

        return [
          [cx - halfWidth, cy - halfHeight] as [number, number],
          [cx - halfWidth, cy + halfHeight] as [number, number],
          [cx + halfWidth, cy - halfHeight] as [number, number],
          [cx + halfWidth, cy + halfHeight] as [number, number],
        ]
      }),
    ],
    width,
    height,
  )
  const currentPoint = projectSpatialPoint(trial.trajectory[scrubIndex] ?? [null, null], projection)
  const validTrajectory = trial.trajectory.filter(
    (point): point is [number, number] => point[0] != null && point[1] != null,
  )
  const startPoint = projectSpatialPoint(validTrajectory[0] ?? [null, null], projection)
  const endPoint = projectSpatialPoint(validTrajectory[validTrajectory.length - 1] ?? [null, null], projection)
  const origin = projectSpatialPoint([0, 0], projection)
  const path = spatialPath(trial.trajectory, projection)

  return (
    <div className="maze-plot">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`Trial ${trial.trialId} maze`}>
        {Array.from({ length: 8 }).map((_, index) => {
          const x = (index / 7) * width
          const y = (index / 7) * height
          return (
            <g key={index}>
              <line x1={x} x2={x} y1="0" y2={height} className="maze-grid" />
              <line x1="0" x2={width} y1={y} y2={y} className="maze-grid" />
            </g>
          )
        })}

        {trial.barriers.map((barrier, index) => {
          const center = projectSpatialPoint([barrier[0], barrier[1]], projection)
          if (!center || barrier[2] == null || barrier[3] == null) {
            return null
          }

          const rectWidth = barrier[2] * 2 * projection.scale
          const rectHeight = barrier[3] * 2 * projection.scale

          return (
            <rect
              key={`${barrier.join('-')}-${index}`}
              x={center.x - rectWidth / 2}
              y={center.y - rectHeight / 2}
              width={rectWidth}
              height={rectHeight}
              rx="6"
              className="maze-barrier"
            />
          )
        })}

        {origin ? (
          <path
            d={`M ${origin.x - 8} ${origin.y} L ${origin.x + 8} ${origin.y} M ${origin.x} ${origin.y - 8} L ${origin.x} ${origin.y + 8}`}
            className="maze-origin"
          />
        ) : null}
        <path d={path} className="maze-trail" />
        {startPoint ? <circle cx={startPoint.x} cy={startPoint.y} r="6.5" className="maze-start" /> : null}
        {endPoint ? (
          <path
            d={`M ${endPoint.x - 6} ${endPoint.y - 6} L ${endPoint.x + 6} ${endPoint.y + 6} M ${endPoint.x + 6} ${endPoint.y - 6} L ${endPoint.x - 6} ${endPoint.y + 6}`}
            className="maze-end"
          />
        ) : null}

        {trial.targets.map((target, index) => {
          const point = projectSpatialPoint(target, projection)
          if (!point) {
            return null
          }

          return (
            <circle
              key={`${target.join('-')}-${index}`}
              cx={point.x}
              cy={point.y}
              r={index === trial.activeTarget ? 10 : 7}
              className={index === trial.activeTarget ? 'maze-target active' : 'maze-target'}
            />
          )
        })}

        {currentPoint ? <circle cx={currentPoint.x} cy={currentPoint.y} r="7" className="maze-current" /> : null}
      </svg>
      <div className="maze-caption">
        <div>
          <span>Scrubbed moment</span>
          <strong>{formatMs(trajectoryOffsets[scrubIndex])}</strong>
        </div>
        <div>
          <span>Maze</span>
          <strong>{trial.mazeId}</strong>
        </div>
        <div>
          <span>Targets / barriers</span>
          <strong>
            {trial.numTargets} / {trial.numBarriers}
          </strong>
        </div>
      </div>
    </div>
  )
}

function ConditionPlot({
  summaries,
  activeCondition,
}: {
  summaries: ConditionSummary[]
  activeCondition: string
}) {
  const width = 760
  const height = 360
  const projection = spatialProjection(
    summaries.flatMap((summary) => {
      const valid = summary.meanTrajectory.filter(
        (point): point is [number, number] => point[0] != null && point[1] != null,
      )
      const start = valid[0] ?? [null, null]
      const end = valid[valid.length - 1] ?? [null, null]
      return [...summary.meanTrajectory, [summary.target[0], summary.target[1]], start, end]
    }),
    width,
    height,
  )

  return (
    <div className="condition-plot">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Condition averaged trajectories">
        {Array.from({ length: 9 }).map((_, index) => {
          const x = (index / 8) * width
          const y = (index / 8) * height
          return (
            <g key={index}>
              <line x1={x} x2={x} y1="0" y2={height} className="maze-grid" />
              <line x1="0" x2={width} y1={y} y2={y} className="maze-grid" />
            </g>
          )
        })}

        {summaries.map((summary) => {
          const accent = summary.id === activeCondition
          const valid = summary.meanTrajectory.filter(
            (point): point is [number, number] => point[0] != null && point[1] != null,
          )
          const start = projectSpatialPoint(valid[0] ?? [null, null], projection)
          const end = projectSpatialPoint(valid[valid.length - 1] ?? [null, null], projection)
          const target = projectSpatialPoint(summary.target, projection)
          return (
            <g key={summary.id}>
              <path
                d={spatialPath(summary.meanTrajectory, projection)}
                fill="none"
                stroke={conditionColor(summary.reachAngle, accent ? 1 : 0.45)}
                strokeWidth={accent ? 3.6 : 2.2}
                strokeLinecap="round"
              />
              {start ? <circle cx={start.x} cy={start.y} r={accent ? 4.5 : 3.5} className="condition-start" /> : null}
              {end ? (
                <path
                  d={`M ${end.x - 6} ${end.y - 6} L ${end.x + 6} ${end.y + 6} M ${end.x + 6} ${end.y - 6} L ${end.x - 6} ${end.y + 6}`}
                  className={accent ? 'condition-end active' : 'condition-end'}
                />
              ) : null}
              {target ? (
                <circle
                  cx={target.x}
                  cy={target.y}
                  r={accent ? 8 : 5.5}
                  className={accent ? 'condition-target active' : 'condition-target'}
                />
              ) : null}
            </g>
          )
        })}
      </svg>
      <div className="condition-chip-row">
        {summaries.map((summary) => (
          <div
            key={summary.id}
            className={`condition-chip ${summary.id === activeCondition ? 'active' : ''}`}
          >
            <span
              className="condition-dot"
              style={{ background: conditionColor(summary.reachAngle, 0.9) }}
            />
            <strong>{summary.id}</strong>
            <em>{summary.count} trials</em>
          </div>
        ))}
      </div>
    </div>
  )
}

function NeuralManifoldPlot({
  trajectories,
  activeCondition,
  conditionAngles,
  offsets,
  zeroIndex,
  scrubIndex,
}: {
  trajectories: NeuralTrajectory[]
  activeCondition: string
  conditionAngles: Record<string, number>
  offsets: number[]
  zeroIndex: number
  scrubIndex: number
}) {
  const width = 460
  const height = 320
  const planarPoints = trajectories.flatMap((trajectory) =>
    trajectory.points.map((point) => [point[0], point[1]] as [number | null, number | null]),
  )
  const extent = pointExtent(planarPoints)

  return (
    <div className="manifold-plot">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Condition neural manifold">
        {trajectories.map((trajectory, index) => {
          const summaryAngle =
            conditionAngles[trajectory.condition] ??
            (index / Math.max(1, trajectories.length)) * Math.PI * 2
          const accent = trajectory.condition === activeCondition
          const planar = trajectory.points.map((point) => [point[0], point[1]] as [number | null, number | null])
          const start = projectPoint(planar[0] ?? [null, null], width, height, extent)
          const event = projectPoint(planar[zeroIndex] ?? [null, null], width, height, extent)
          const current = projectPoint(planar[scrubIndex] ?? [null, null], width, height, extent)

          return (
            <g key={trajectory.condition}>
              <path
                d={trajectoryPath(planar, width, height, extent)}
                fill="none"
                stroke={conditionColor(summaryAngle, accent ? 0.95 : 0.35)}
                strokeWidth={accent ? 3.5 : 2}
              />
              {start ? <circle cx={start.x} cy={start.y} r="4" className="manifold-start" /> : null}
              {event ? <circle cx={event.x} cy={event.y} r="6" className="manifold-event" /> : null}
              {current ? (
                <circle
                  cx={current.x}
                  cy={current.y}
                  r={accent ? 7 : 5}
                  fill={conditionColor(summaryAngle, accent ? 0.95 : 0.5)}
                />
              ) : null}
            </g>
          )
        })}
      </svg>
      <div className="manifold-caption">
        <span>Dots trace condition means through PC1/PC2 space.</span>
        <strong>{formatMs(offsets[scrubIndex] ?? null)}</strong>
      </div>
    </div>
  )
}

function UnitPsthPlot({
  offsets,
  unit,
}: {
  offsets: number[]
  unit: FeaturedUnit
}) {
  const series = Object.entries(unit.psthByCondition).map(([condition, values], index) => ({
    label: condition,
    color: conditionColor((index / Math.max(1, Object.keys(unit.psthByCondition).length)) * Math.PI * 2, 0.85),
    values,
  }))

  return <LinePlot offsets={offsets} series={series} markerOffset={0} markerLabel="move onset" />
}

function DecoderTrajectoryPlot({
  truth,
  prediction,
}: {
  truth: [number | null, number | null][]
  prediction: [number | null, number | null][]
}) {
  const width = 220
  const height = 170
  const extent = pointExtent([...truth, ...prediction])
  const truthSegments = trajectorySegments(truth, width, height, extent)
  const predictionSegments = trajectorySegments(prediction, width, height, extent)
  const truthPoints = projectTrajectoryPoints(truth, width, height, extent).filter(
    (point): point is { x: number; y: number } => point != null,
  )
  const predictionPoints = projectTrajectoryPoints(prediction, width, height, extent).filter(
    (point): point is { x: number; y: number } => point != null,
  )
  const truthEnd = truthPoints.at(-1) ?? null
  const predictionEnd = predictionPoints.at(-1) ?? null

  return (
    <div className="decoder-trajectory-plot">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="decoded trajectory overlay">
        {[0.25, 0.5, 0.75].map((fraction) => (
          <g key={fraction}>
            <line x1={width * fraction} x2={width * fraction} y1="0" y2={height} className="maze-grid" />
            <line x1="0" x2={width} y1={height * fraction} y2={height * fraction} className="maze-grid" />
          </g>
        ))}
        {truthSegments.map((segment, index) => (
          <line
            key={`truth-${index}`}
            x1={segment.x1}
            y1={segment.y1}
            x2={segment.x2}
            y2={segment.y2}
            className="decoder-trajectory-segment decoder-truth-path"
            style={{
              opacity: 0.18 + segment.progress * 0.78,
              strokeWidth: 1.8 + segment.progress * 1.5,
            }}
          />
        ))}
        {predictionSegments.map((segment, index) => (
          <line
            key={`prediction-${index}`}
            x1={segment.x1}
            y1={segment.y1}
            x2={segment.x2}
            y2={segment.y2}
            className="decoder-trajectory-segment decoder-prediction-path"
            style={{
              opacity: 0.14 + segment.progress * 0.68,
              strokeWidth: 1.25 + segment.progress * 0.9,
            }}
          />
        ))}
        {truthEnd ? <circle cx={truthEnd.x} cy={truthEnd.y} r="3.8" className="decoder-end-marker truth" /> : null}
        {predictionEnd ? (
          <circle cx={predictionEnd.x} cy={predictionEnd.y} r="4.2" className="decoder-end-marker prediction" />
        ) : null}
      </svg>
    </div>
  )
}

const VIEW_META: Record<
  WorkspaceView,
  { eyebrow: string; title: string; description: string }
> = {
  trajectory: {
    eyebrow: 'Trajectory',
    title: 'Single-trial trajectory',
    description: 'Inspect one movement path, its timing, and the paired population activity.',
  },
  conditions: {
    eyebrow: 'Conditions',
    title: 'Condition structure',
    description: 'Compare repeated reach patterns and their low-dimensional neural signatures.',
  },
  decoders: {
    eyebrow: 'Decoders',
    title: 'Decoder comparison',
    description: 'Review one validation run at a time with headline metrics and overlay examples.',
  },
  units: {
    eyebrow: 'Units',
    title: 'Unit tuning',
    description: 'Focus on one example neuron and how its PSTH changes across conditions.',
  },
  session: {
    eyebrow: 'Session',
    title: 'Dataset fingerprints',
    description: 'Check the distributions, provenance, and caveats that frame every decoder result.',
  },
}

function App() {
  const [data, setData] = useState<ExplorerData | null>(null)
  const [decoderRuns, setDecoderRuns] = useState<DecoderRun[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [activeView, setActiveView] = useState<WorkspaceView>('trajectory')
  const [search, setSearch] = useState('')
  const [splitFilter, setSplitFilter] = useState('all')
  const [versionFilter, setVersionFilter] = useState('all')
  const [conditionFilter, setConditionFilter] = useState('all')
  const [selectedTrialId, setSelectedTrialId] = useState<number | null>(null)
  const [selectedUnitId, setSelectedUnitId] = useState<string | null>(null)
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)
  const [scrubMs, setScrubMs] = useState(0)
  const [isPending, startTransition] = useTransition()
  const deferredSearch = useDeferredValue(search)

  useEffect(() => {
    let active = true

    async function load() {
      try {
        setLoading(true)
        const [explorerResponse, decoderResponse] = await Promise.all([
          fetch('/data/mc_maze_explorer.json'),
          fetch('/data/decoder_runs.json').catch(() => null),
        ])
        if (!explorerResponse.ok) {
          throw new Error(`Failed to load explorer payload (${explorerResponse.status})`)
        }
        const payload = (await explorerResponse.json()) as ExplorerData
        const decoderPayload =
          decoderResponse && decoderResponse.ok
            ? ((await decoderResponse.json()) as DecoderRunsData)
            : { generatedAt: '', runs: [] }
        if (!active) {
          return
        }

        setData(payload)
        const sortedRuns = sortDecoderRuns(decoderPayload.runs)
        setDecoderRuns(sortedRuns)
        setSelectedTrialId(payload.trials[0]?.trialId ?? null)
        setSelectedUnitId(payload.units.featured[0]?.unitId ?? null)
        setSelectedRunId(sortedRuns[0]?.runId ?? null)
      } catch (loadError) {
        if (!active) {
          return
        }

        setError(loadError instanceof Error ? loadError.message : 'Unknown loading error')
      } finally {
        if (active) {
          setLoading(false)
        }
      }
    }

    void load()

    return () => {
      active = false
    }
  }, [])

  const conditionOptions = data
    ? Object.entries(
        data.trials.reduce<Record<string, number>>((counts, trial) => {
          const matchesSplit = splitFilter === 'all' || trial.split === splitFilter
          const matchesVersion =
            versionFilter === 'all' || String(trial.trialVersion) === versionFilter

          if (!matchesSplit || !matchesVersion) {
            return counts
          }

          counts[trial.condition] = (counts[trial.condition] ?? 0) + 1
          return counts
        }, {}),
      ).sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]))
    : []

  useEffect(() => {
    if (
      conditionFilter !== 'all' &&
      !conditionOptions.some(([condition]) => condition === conditionFilter)
    ) {
      setConditionFilter('all')
    }
  }, [conditionFilter, conditionOptions])

  const filteredTrials =
    data?.trials.filter((trial) => {
      const matchesSearch =
        deferredSearch.trim().length === 0 ||
        trial.condition.toLowerCase().includes(deferredSearch.toLowerCase()) ||
        String(trial.trialId).includes(deferredSearch)

      const matchesSplit = splitFilter === 'all' || trial.split === splitFilter
      const matchesVersion =
        versionFilter === 'all' || String(trial.trialVersion) === versionFilter
      const matchesCondition =
        conditionFilter === 'all' || trial.condition === conditionFilter

      return matchesSearch && matchesSplit && matchesVersion && matchesCondition
    }) ?? []

  if (loading) {
    return <main className="state-screen">Loading explorer…</main>
  }

  if (error || !data) {
    return (
      <main className="state-screen">
        <p>{error ?? 'Explorer payload missing.'}</p>
        <code>uv run python export_mc_maze_frontend_data.py</code>
      </main>
    )
  }

  const selectedTrial =
    filteredTrials.find((trial) => trial.trialId === selectedTrialId) ??
    filteredTrials[0] ??
    data.trials[0]
  const activeCondition = conditionFilter === 'all' ? selectedTrial.condition : conditionFilter
  const conditionSummaries = data.conditions.summaries
  const conditionAngles = Object.fromEntries(
    conditionSummaries.map((summary) => [summary.id, summary.reachAngle]),
  )
  const featuredUnit =
    data.units.featured.find((unit) => unit.unitId === selectedUnitId) ?? data.units.featured[0]
  const trajectoryScrubIndex = closestIndex(data.overview.trajectoryOffsetsMs, scrubMs)
  const spikeScrubIndex = closestIndex(data.overview.spikeOffsetsMs, scrubMs)
  const rtAccentIndex = Math.floor(data.overview.reactionTimeHistogram.centers.length * 0.5)
  const rateAccentIndex = Math.floor(data.overview.firingRateHistogram.centers.length * 0.6)
  const delayAccentIndex = Math.floor(data.overview.delayHistogram.centers.length * 0.5)
  const averageFeaturedRate =
    data.units.all.reduce((total, unit) => total + (unit.meanRateHz ?? 0), 0) / data.units.all.length
  const selectedRun = decoderRuns.find((run) => run.runId === selectedRunId) ?? decoderRuns[0] ?? null
  const selectedConditionSummary =
    conditionSummaries.find((summary) => summary.id === activeCondition) ?? conditionSummaries[0]
  const stageMeta = VIEW_META[activeView]

  const stageContent = {
    trajectory: (
      <>
        <div className="stage-controls-panel">
          <h3 className="controls-title">Trial selection</h3>
          <div className="control-section">
            <label className="control">
              <span>Search</span>
              <input
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="trial id or condition"
              />
            </label>
            <div className="filter-row">
              <label className="control compact">
                <span>Split</span>
                <select value={splitFilter} onChange={(event) => setSplitFilter(event.target.value)}>
                  <option value="all">all</option>
                  {Object.keys(data.meta.splitCounts).map((split) => (
                    <option key={split} value={split}>
                      {split}
                    </option>
                  ))}
                </select>
              </label>
              <label className="control compact">
                <span>Version</span>
                <select value={versionFilter} onChange={(event) => setVersionFilter(event.target.value)}>
                  <option value="all">all</option>
                  {Object.keys(data.meta.trialVersionCounts).map((version) => (
                    <option key={version} value={version}>
                      v{version}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <label className="control">
              <span>Condition</span>
              <select value={conditionFilter} onChange={(event) => setConditionFilter(event.target.value)}>
                <option value="all">all conditions ({conditionOptions.length})</option>
                {conditionOptions.map(([condition, count]) => (
                  <option key={condition} value={condition}>
                    {condition} ({count})
                  </option>
                ))}
              </select>
            </label>
            <div className="filter-caption">
              <span>{formatCompact(filteredTrials.length)} visible trials</span>
              {isPending ? <em>updating…</em> : null}
            </div>
          </div>
          <div className="trial-list">
            {filteredTrials.map((trial) => (
              <button
                key={trial.trialId}
                className={trial.trialId === selectedTrial.trialId ? 'trial-item active' : 'trial-item'}
                onClick={() =>
                  startTransition(() => {
                    setSelectedTrialId(trial.trialId)
                    setScrubMs(0)
                  })
                }
              >
                <div>
                  <span>trial {trial.trialId}</span>
                  <strong>{trial.condition}</strong>
                </div>
                <div>
                  <span>{trial.split}</span>
                  <strong>{formatMs(trial.rtMs)}</strong>
                </div>
              </button>
            ))}
          </div>
        </div>
        <Panel title={`Trial ${selectedTrial.trialId}`} eyebrow={selectedTrial.condition}>
        <div className="trial-summary">
          <div>
            <span>Reaction time</span>
            <strong>{formatMs(selectedTrial.rtMs)}</strong>
          </div>
          <div>
            <span>Go cue delay</span>
            <strong>{formatMs(selectedTrial.delayMs)}</strong>
          </div>
          <div>
            <span>Split / version</span>
            <strong>
              {selectedTrial.split} / v{selectedTrial.trialVersion}
            </strong>
          </div>
        </div>

        <div className="selected-grid">
          <MazePlot
            trial={selectedTrial}
            scrubIndex={trajectoryScrubIndex}
            trajectoryOffsets={data.overview.trajectoryOffsetsMs}
          />
          <div className="selected-dynamics">
            <LinePlot
              offsets={data.overview.spikeOffsetsMs}
              markerOffset={scrubMs}
              markerLabel={`scrub ${formatMs(scrubMs)}`}
              series={[
                {
                  label: 'selected speed',
                  color: 'var(--signal-accent)',
                  values: selectedTrial.speed,
                },
                {
                  label: 'session mean speed',
                  color: 'rgba(207, 248, 98, 0.38)',
                  values: data.overview.meanSpeed,
                  dashed: true,
                },
              ]}
            />
            <LinePlot
              offsets={data.overview.spikeOffsetsMs}
              markerOffset={scrubMs}
              markerLabel={`scrub ${formatMs(scrubMs)}`}
              series={[
                {
                  label: 'selected population rate',
                  color: '#ff8c69',
                  values: selectedTrial.populationRate,
                },
                {
                  label: 'M1 mean rate',
                  color: 'rgba(207, 248, 98, 0.55)',
                  values: data.overview.meanM1Rate,
                  dashed: true,
                },
                {
                  label: 'PMd mean rate',
                  color: 'rgba(255, 140, 105, 0.4)',
                  values: data.overview.meanPMdRate,
                  dashed: true,
                },
              ]}
            />
          </div>
        </div>

        <div className="scrubber-panel">
          <div className="scrubber-copy">
            <span>Movement scrubber</span>
            <strong>{formatMs(scrubMs)}</strong>
          </div>
          <input
            type="range"
            min={data.overview.trajectoryOffsetsMs[0]}
            max={data.overview.trajectoryOffsetsMs[data.overview.trajectoryOffsetsMs.length - 1]}
            step={data.meta.binWidthMs}
            value={scrubMs}
            onChange={(event) => setScrubMs(Number(event.target.value))}
          />
          <div className="timeline-events">
            <span>target on {formatMs(selectedTrial.timesMs.targetOn)}</span>
            <span>go cue {formatMs(selectedTrial.timesMs.goCue)}</span>
            <span>move onset {formatMs(selectedTrial.timesMs.moveOnset)}</span>
          </div>
        </div>
      </Panel>
      </>
    ),
    conditions: (
      <>
        <div className="stage-controls-panel">
          <h3 className="controls-title">Condition selection</h3>
          <div className="condition-list">
            {conditionSummaries.map((summary) => (
              <button key={summary.id} onClick={() => setConditionFilter(summary.id)} className={summary.id === activeCondition ? 'active' : ''}>
                <span>{summary.id}</span>
                <strong>{summary.count} trials</strong>
              </button>
            ))}
          </div>
        </div>
        <Panel title={selectedConditionSummary?.id ?? 'Condition atlas'} eyebrow="Repeated reach geometry">
          {selectedConditionSummary ? (
            <div className="focus-strip">
              <div>
                <span>Trials</span>
                <strong>{selectedConditionSummary.count}</strong>
              </div>
              <div>
                <span>Target</span>
                <strong>
                  {formatCompact(selectedConditionSummary.target[0])}, {formatCompact(selectedConditionSummary.target[1])}
                </strong>
              </div>
            </div>
          ) : null}
          <ConditionPlot summaries={conditionSummaries} activeCondition={activeCondition} />
        </Panel>
        <Panel title="Population manifold" eyebrow="Condition-averaged trajectories">
          <NeuralManifoldPlot
            trajectories={data.conditions.neuralTrajectories}
            activeCondition={activeCondition}
            conditionAngles={conditionAngles}
            offsets={data.overview.spikeOffsetsMs}
            zeroIndex={data.conditions.zeroIndex}
            scrubIndex={spikeScrubIndex}
          />
        </Panel>
      </>
    ),
    decoders: (
      <>
        {decoderRuns.length > 0 && (
          <div className="stage-controls-panel">
            <h3 className="controls-title">Decoder runs</h3>
            <div className="decoder-run-list">
              {decoderRuns.map((run) => (
                <button
                  key={run.runId}
                  className={run.runId === selectedRun?.runId ? 'decoder-run active' : 'decoder-run'}
                  onClick={() => setSelectedRunId(run.runId)}
                >
                  <div>
                    <span>{run.decoder.label}</span>
                    <strong>{run.decoder.id}</strong>
                  </div>
                  <div>
                    <span>val rmse</span>
                    <strong>{run.metrics.rmse == null ? 'n/a' : run.metrics.rmse.toFixed(3)}</strong>
                  </div>
                  <div>
                    <span>step r²</span>
                    <strong>{run.metrics.stepR2 == null ? 'n/a' : run.metrics.stepR2.toFixed(3)}</strong>
                  </div>
                </button>
              ))}
            </div>
          </div>
        )}
        {selectedRun ? (
          <Panel title={selectedRun.decoder.label} eyebrow="Validation run">
        <div className="decoder-run-metrics">
          <div>
            <span>Target</span>
            <strong>{selectedRun.task.target_name}</strong>
          </div>
          <div>
            <span>Step R²</span>
            <strong>
              {selectedRun.metrics.stepR2 == null ? 'n/a' : selectedRun.metrics.stepR2.toFixed(3)}
            </strong>
          </div>
          <div>
            <span>Step RMSE</span>
            <strong>
              {selectedRun.metrics.stepRmse == null ? 'n/a' : selectedRun.metrics.stepRmse.toFixed(3)}
            </strong>
          </div>
          <div>
            <span>RMSE</span>
            <strong>
              {selectedRun.metrics.rmse == null ? 'n/a' : selectedRun.metrics.rmse.toFixed(3)}
            </strong>
          </div>
          <div>
            <span>Window</span>
            <strong>
              {selectedRun.task.window_ms[0]}…{selectedRun.task.window_ms[1]} ms
            </strong>
          </div>
          <div>
            <span>Endpoint RMSE</span>
            <strong>
              {selectedRun.metrics.endpointRmse == null ? 'n/a' : selectedRun.metrics.endpointRmse.toFixed(3)}
            </strong>
          </div>
          <div>
            <span>Rollout R²</span>
            <strong>{selectedRun.metrics.r2 == null ? 'n/a' : selectedRun.metrics.r2.toFixed(3)}</strong>
          </div>
        </div>
        <div className="decoder-run-meta">
          <span>{formatRunTime(selectedRun.createdAt)}</span>
          <span>{selectedRun.dataset.nUnits} held-in units</span>
          <span>{selectedRun.dataset.nValTrials} val trials</span>
        </div>
        <div className="decoder-gallery-legend">
          <div>
            <span className="trajectory-legend-glyph truth" />
            <span>actual</span>
          </div>
          <div>
            <span className="trajectory-legend-glyph prediction" />
            <span>predicted</span>
          </div>
          <div>
            <span className="trajectory-time-ramp" />
            <span>earlier to later</span>
          </div>
        </div>
        <div className="decoder-condition-chips">
          {selectedRun.conditions.map((condition) => (
            <div key={condition.condition} className="decoder-condition-chip">
              <span>{condition.condition}</span>
              <strong>{condition.rmse == null ? 'n/a' : condition.rmse.toFixed(3)}</strong>
            </div>
          ))}
        </div>
        <div className="decoder-example-grid">
          {selectedRun.examples.map((example) => (
            <div key={`${selectedRun.runId}-${example.slot}-${example.trialId}`} className="decoder-example-card">
              <div className="decoder-example-head">
                <div>
                  <span>{example.slot}</span>
                  <strong>trial {example.trialId}</strong>
                </div>
                <div>
                  <span>rmse</span>
                  <strong>{example.rmse == null ? 'n/a' : example.rmse.toFixed(3)}</strong>
                </div>
              </div>
              <p className="decoder-example-condition">{example.condition}</p>
              <DecoderTrajectoryPlot truth={example.truth} prediction={example.prediction} />
            </div>
          ))}
        </div>
      </Panel>
        ) : (
          <Panel title="Decoder comparison" eyebrow="No runs yet">
            <div className="empty-state-block">
              <p>Run a decoder to populate this view.</p>
              <code>uv run python decoder_runner.py --decoder condition-mean</code>
            </div>
          </Panel>
        )}
      </>
    ),
    units: (
      <>
        <div className="stage-controls-panel">
          <h3 className="controls-title">Featured units</h3>
          <div className="unit-list">
            {data.units.featured.map((unit) => (
              <button
                key={unit.unitId}
                className={unit.unitId === featuredUnit.unitId ? 'unit-chip active' : 'unit-chip'}
                onClick={() => setSelectedUnitId(unit.unitId)}
              >
                <span>{unit.region}</span>
                <strong>{unit.unitId}</strong>
              </button>
            ))}
          </div>
        </div>
        <Panel title={`Unit ${featuredUnit.unitId}`} eyebrow={`${featuredUnit.region} example unit`}>
        <div className="unit-metrics">
          <div>
            <span>Mean rate</span>
            <strong>{formatCompact(featuredUnit.meanRateHz)} Hz</strong>
          </div>
          <div>
            <span>Movement gain</span>
            <strong>{formatCompact(featuredUnit.movementModulationHz)} Hz</strong>
          </div>
          <div>
            <span>Status</span>
            <strong>{featuredUnit.heldout ? 'held-out' : 'held-in'}</strong>
          </div>
        </div>
        <UnitPsthPlot offsets={data.overview.spikeOffsetsMs} unit={featuredUnit} />
      </Panel>
      </>
    ),
    session: (
      <>
        <Panel title="Dataset fingerprints" eyebrow="Task-scale distributions">
          <div className="fingerprint-grid">
            <div>
              <span className="mini-label">Reaction time</span>
              <HistogramPlot histogram={data.overview.reactionTimeHistogram} accentIndex={rtAccentIndex} valueSuffix=" ms" />
            </div>
            <div>
              <span className="mini-label">Cue delay</span>
              <HistogramPlot histogram={data.overview.delayHistogram} accentIndex={delayAccentIndex} valueSuffix=" ms" />
            </div>
            <div>
              <span className="mini-label">Mean firing rate</span>
              <HistogramPlot histogram={data.overview.firingRateHistogram} accentIndex={rateAccentIndex} valueSuffix=" Hz" />
            </div>
          </div>
        </Panel>
        <Panel title="Session readout" eyebrow="Provenance and guardrails">
          <div className="readout-grid">
            <StatBlock label="PMd units" value={formatCompact(data.meta.regionCounts.PMd)} />
            <StatBlock label="M1 units" value={formatCompact(data.meta.regionCounts.M1)} />
            <StatBlock label="Held-out" value={formatCompact(data.meta.heldoutCounts.true ?? 0)} />
            <StatBlock label="Mean unit rate" value={`${formatCompact(averageFeaturedRate)} Hz`} />
          </div>
          <div className="signal-list">
            {data.meta.signalFields.map((field) => (
              <span key={field}>{field}</span>
            ))}
          </div>
          <code className="source-path">{data.meta.sourcePath}</code>
          <ul className="caveat-list">
            {data.meta.caveats.map((caveat) => (
              <li key={caveat}>{caveat}</li>
            ))}
          </ul>
        </Panel>
      </>
    ),
  }[activeView]

  return (
    <main className="app-shell">
      <motion.aside
        className="nav-sidebar"
        initial={{ opacity: 0, x: -18 }}
        animate={{ opacity: 1, x: 0 }}
        transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
      >
        <div className="sidebar-top">
          <p className="eyebrow">Neural decoder workspace</p>
          <h1>{data.meta.sessionName}</h1>
          <p className="header-copy">
            Local MC_Maze workspace for one focused analysis surface at a time.
          </p>
        </div>

        <div className="sidebar-metrics">
          <div>
            <span>Trials</span>
            <strong>{formatCompact(data.meta.trialCount)}</strong>
          </div>
          <div>
            <span>Units</span>
            <strong>{formatCompact(data.meta.unitCount)}</strong>
          </div>
          <div>
            <span>Duration</span>
            <strong>{formatCompact(data.meta.durationS)} s</strong>
          </div>
          <div>
            <span>Bin width</span>
            <strong>{data.meta.binWidthMs} ms</strong>
          </div>
        </div>

        <nav className="nav-stack" aria-label="Workspace navigation">
          {(Object.keys(VIEW_META) as WorkspaceView[]).map((view) => (
            <button
              key={view}
              className={activeView === view ? 'nav-button active' : 'nav-button'}
              onClick={() => setActiveView(view)}
            >
              <span>{VIEW_META[view].eyebrow}</span>
              <strong>{VIEW_META[view].title}</strong>
            </button>
          ))}
        </nav>
      </motion.aside>

      <section className="workspace-stage">
        <motion.header
          className="stage-header"
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.05, duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
        >
          <p className="eyebrow">{stageMeta.eyebrow}</p>
          <h2>{stageMeta.title}</h2>
          <p className="stage-copy">{stageMeta.description}</p>
        </motion.header>

        <AnimatePresence mode="wait">
          <motion.div
            key={activeView}
            className="stage-view"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
          >
            {stageContent}
          </motion.div>
        </AnimatePresence>
      </section>
    </main>
  )
}

export default App
