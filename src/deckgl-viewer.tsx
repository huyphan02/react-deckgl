import {DeckGL} from "@deck.gl/react";
import {ScenegraphLayer} from "@deck.gl/mesh-layers";
import {COORDINATE_SYSTEM, OrbitView} from "@deck.gl/core";
import {IconLayer} from "@deck.gl/layers";
import {GLTFLoader, postProcessGLTF} from "@loaders.gl/gltf";
import {getMeshBoundingBox} from "@loaders.gl/schema";
import {Matrix4} from "@math.gl/core";
import {useCallback, useEffect, useMemo, useState} from "react";
import type {GLTFNodePostprocessed, GLTFPostprocessed} from "@loaders.gl/gltf";

const ROOT_STYLE: React.CSSProperties = {width: "100%", height: "100%"};
const ERROR_STYLE: React.CSSProperties = {color: "red", padding: 20};

/** Stress-test instance count (split across electricity / humidity / temperature icons). */
const STRESS_DEVICE_COUNT = 1000;

/**
 * Seeded randomness so refreshes keep the same layout.
 * Change this to reshuffle placement.
 */
const STRESS_SEED = 1337;

const SCENEGRAPH_URL = "/building.glb";

/**
 * Fallback only if GLB bounds fail to compute (should be rare).
 */
const FALLBACK_BOUNDS = {
  x: [-70, 70] as const,
  y: [1.5, 22] as const,
  z: [-70, 70] as const,
};

/** Slightly shrink AABB toward center so icons stay inside the mesh shell. */
const BOUNDS_SHRINK = 0.94;

type DeviceKind = "electricity" | "humidity" | "temperature" | "airquality";

type DeviceDatum = {
  position: [number, number, number];
  kind: DeviceKind;
};

type AxisBounds = {
  x: readonly [number, number];
  y: readonly [number, number];
  z: readonly [number, number];
};

const DEVICE_ICON_DEF: Record<
  DeviceKind,
  {url: string; width: number; height: number; anchorX: number; anchorY: number}
> = {
  electricity: {
    url: "/electricity.svg",
    width: 48,
    height: 48,
    anchorX: 24,
    anchorY: 24,
  },
  humidity: {
    url: "/humidity.svg",
    width: 28,
    height: 28,
    anchorX: 14,
    anchorY: 14,
  },
  temperature: {
    url: "/temperature.svg",
    width: 28,
    height: 28,
    anchorX: 14,
    anchorY: 14,
  },
  airquality: {
    url: "/air-quality.svg",
    width: 28,
    height: 28,
    anchorX: 14,
    anchorY: 14,
  },
};

function mulberry32(seed: number) {
  // Small, fast, deterministic PRNG (good enough for placement jitter).
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Low-discrepancy sequence in [0,1) — fills volume evenly without grid “bands”. */
function halton1D(index: number, base: number) {
  let f = 1;
  let r = 0;
  let i = index + 1;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

function wrap01(t: number) {
  const x = t % 1;
  return x < 0 ? x + 1 : x;
}

function getNodeLocalMatrix(node: GLTFNodePostprocessed): Matrix4 {
  if (node.matrix?.length === 16) {
    return new Matrix4(node.matrix);
  }
  const t = node.translation ?? [0, 0, 0];
  const r = node.rotation ?? [0, 0, 0, 1];
  const s = node.scale ?? [1, 1, 1];
  const S = new Matrix4().scale(s);
  const R = new Matrix4().fromQuaternion(r);
  const T = new Matrix4().translate(t);
  const RS = new Matrix4(R).multiplyRight(S);
  return new Matrix4(T).multiplyRight(RS);
}

function expandAabbWithPrimitive(
  world: Matrix4,
  min: number[],
  max: number[],
  acc: {min: [number, number, number]; max: [number, number, number]},
  primitiveCentersWorld: Array<[number, number, number]>,
) {
  const corners: ReadonlyArray<readonly [number, number, number]> = [
    [min[0], min[1], min[2]],
    [max[0], min[1], min[2]],
    [min[0], max[1], min[2]],
    [max[0], max[1], min[2]],
    [min[0], min[1], max[2]],
    [max[0], min[1], max[2]],
    [min[0], max[1], max[2]],
    [max[0], max[1], max[2]],
  ];
  for (const c of corners) {
    const p = world.transformAsPoint([c[0], c[1], c[2]]);
    acc.min[0] = Math.min(acc.min[0], p[0]);
    acc.min[1] = Math.min(acc.min[1], p[1]);
    acc.min[2] = Math.min(acc.min[2], p[2]);
    acc.max[0] = Math.max(acc.max[0], p[0]);
    acc.max[1] = Math.max(acc.max[1], p[1]);
    acc.max[2] = Math.max(acc.max[2], p[2]);
  }
  const lc = world.transformAsPoint([
    (min[0] + max[0]) / 2,
    (min[1] + max[1]) / 2,
    (min[2] + max[2]) / 2,
  ]);
  primitiveCentersWorld.push([lc[0], lc[1], lc[2]]);
}

function visitNodeForBounds(
  node: GLTFNodePostprocessed,
  parentWorld: Matrix4,
  acc: {min: [number, number, number]; max: [number, number, number]},
  primitiveCentersWorld: Array<[number, number, number]>,
) {
  const local = getNodeLocalMatrix(node);
  const world = new Matrix4(parentWorld).multiplyRight(local);

  if (node.mesh?.primitives) {
    for (const prim of node.mesh.primitives) {
      const pos = prim.attributes.POSITION;
      if (!pos) continue;
      let min = pos.min;
      let max = pos.max;
      if (!min || !max) {
        if (!pos.value) continue;
        const box = getMeshBoundingBox({
          POSITION: {value: pos.value, size: 3},
        });
        min = box[0];
        max = box[1];
      }
      if (!min || !max) continue;
      expandAabbWithPrimitive(world, min, max, acc, primitiveCentersWorld);
    }
  }

  for (const child of node.children ?? []) {
    visitNodeForBounds(child, world, acc, primitiveCentersWorld);
  }
}

/**
 * Full union AABB often includes “ribbon” meshes (ground/far LOD) on one axis, which makes
 * uniform 3D sampling stack in screen space. Tighten any axis that is much longer than the
 * others using primitive center percentiles.
 */
function tightenAxisBoundsToPrimitiveMass(
  acc: {min: [number, number, number]; max: [number, number, number]},
  primitiveCentersWorld: Array<[number, number, number]>,
  outlierRatio = 4,
  percentileLo = 0.06,
  percentileHi = 0.94,
) {
  if (primitiveCentersWorld.length < 4) return;

  const sx = acc.max[0] - acc.min[0];
  const sy = acc.max[1] - acc.min[1];
  const sz = acc.max[2] - acc.min[2];
  const spans = [sx, sy, sz].filter(s => s > 0).sort((a, b) => a - b);
  if (spans.length < 2) return;
  const medianSpan = spans[Math.floor(spans.length / 2)];

  const padFrac = 0.08;
  for (let axis = 0; axis < 3; axis++) {
    const r = acc.max[axis] - acc.min[axis];
    if (!(r > medianSpan * outlierRatio)) continue;

    const coords = primitiveCentersWorld
      .map(c => c[axis])
      .filter(Number.isFinite)
      .sort((a, b) => a - b);
    if (coords.length < 4) continue;
    const i0 = Math.max(0, Math.floor(coords.length * percentileLo));
    const i1 = Math.min(
      coords.length - 1,
      Math.ceil(coords.length * percentileHi) - 1,
    );
    const lo = coords[i0];
    const hi = coords[Math.max(i0, i1)];
    const pad = (hi - lo) * padFrac;
    acc.min[axis] = lo - pad;
    acc.max[axis] = hi + pad;
  }
}

/**
 * If one axis is still extremely long (common with site/terrain meshes), cap it to a length
 * derived from the floor-plan extent so 3D sampling does not collapse in screen space.
 */
function capSlenderAxisToFootprint(
  acc: {min: [number, number, number]; max: [number, number, number]},
  primitiveCentersWorld: Array<[number, number, number]>,
  maxAspectToFootprint = 1.75,
  halfExtentFactor = 0.95,
) {
  if (primitiveCentersWorld.length === 0) return;

  const sx = acc.max[0] - acc.min[0];
  const sy = acc.max[1] - acc.min[1];
  const footprintLo = Math.min(sx, sy);
  const footprintHi = Math.max(sx, sy, 1e-6);

  for (let axis = 0; axis < 3; axis++) {
    const span = acc.max[axis] - acc.min[axis];
    if (!(span > footprintHi * maxAspectToFootprint)) continue;
    const coords = primitiveCentersWorld
      .map(c => c[axis])
      .filter(Number.isFinite)
      .sort((a, b) => a - b);
    const mid =
      coords[Math.floor(coords.length / 2)] ??
      (acc.min[axis] + acc.max[axis]) / 2;
    // Use the *shorter* plan edge so depth doesn't stay as long as the longest wall run.
    const half = Math.max(footprintLo, 1e-6) * halfExtentFactor;
    acc.min[axis] = mid - half;
    acc.max[axis] = mid + half;
  }
}

function shrinkAxisBounds(
  min: [number, number, number],
  max: [number, number, number],
  factor: number,
): AxisBounds {
  const cx = (min[0] + max[0]) / 2;
  const cy = (min[1] + max[1]) / 2;
  const cz = (min[2] + max[2]) / 2;
  const hx = ((max[0] - min[0]) / 2) * factor;
  const hy = ((max[1] - min[1]) / 2) * factor;
  const hz = ((max[2] - min[2]) / 2) * factor;
  return {
    x: [cx - hx, cx + hx],
    y: [cy - hy, cy + hy],
    z: [cz - hz, cz + hz],
  };
}

async function computeAxisBoundsFromGlb(
  url: string,
): Promise<AxisBounds | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const arrayBuffer = await res.arrayBuffer();
    const gltfWithBuffers = await GLTFLoader.parse(
      arrayBuffer,
      {
        ...GLTFLoader.options,
        gltf: {...GLTFLoader.options.gltf, loadImages: false},
      },
      undefined,
    );
    const post = postProcessGLTF(gltfWithBuffers) as GLTFPostprocessed;
    const scene = post.scene ?? post.scenes?.[0];
    const roots = scene?.nodes;
    if (!roots?.length) return null;

    const acc = {
      min: [Infinity, Infinity, Infinity] as [number, number, number],
      max: [-Infinity, -Infinity, -Infinity] as [number, number, number],
    };
    const primitiveCentersWorld: Array<[number, number, number]> = [];
    const identity = new Matrix4();
    for (const root of roots) {
      visitNodeForBounds(root, identity, acc, primitiveCentersWorld);
    }
    if (!Number.isFinite(acc.min[0]) || !Number.isFinite(acc.max[0])) {
      return null;
    }
    tightenAxisBoundsToPrimitiveMass(acc, primitiveCentersWorld);
    capSlenderAxisToFootprint(acc, primitiveCentersWorld);
    return shrinkAxisBounds(acc.min, acc.max, BOUNDS_SHRINK);
  } catch (e) {
    console.warn("computeAxisBoundsFromGlb failed", e);
    return null;
  }
}

function buildStressDevices(bounds: AxisBounds): DeviceDatum[] {
  const kinds: DeviceKind[] = ["electricity", "humidity", "temperature"];
  const devices: DeviceDatum[] = [];
  const rand = mulberry32(STRESS_SEED);

  const x0 = bounds.x[0];
  const x1 = bounds.x[1];
  const y0 = bounds.y[0];
  const y1 = bounds.y[1];
  const z0 = bounds.z[0];
  const z1 = bounds.z[1];

  const sx = x1 - x0;
  const sy = y1 - y0;
  const sz = z1 - z0;

  for (let i = 0; i < STRESS_DEVICE_COUNT; i++) {
    const kind = kinds[i % 3];
    // Halton on coprime bases + tiny jitter breaks residual structure.
    const jx = wrap01(halton1D(i, 2) + (rand() - 0.5) * 0.02);
    const jy = wrap01(halton1D(i, 3) + (rand() - 0.5) * 0.02);
    const jz = wrap01(halton1D(i, 5) + (rand() - 0.5) * 0.02);
    const x = x0 + jx * sx;
    const y = y0 + jy * sy;
    const z = z0 + jz * sz;

    devices.push({position: [x, y, z], kind});
  }

  return devices;
}

export const DeckGLViewer = () => {
  const [error, setError] = useState<string | null>(null);
  const [scatterBounds, setScatterBounds] = useState<AxisBounds | null>(null);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const b = await computeAxisBoundsFromGlb(SCENEGRAPH_URL);
      if (cancelled) return;
      setScatterBounds(
        b ?? {
          x: [FALLBACK_BOUNDS.x[0], FALLBACK_BOUNDS.x[1]],
          y: [FALLBACK_BOUNDS.y[0], FALLBACK_BOUNDS.y[1]],
          z: [FALLBACK_BOUNDS.z[0], FALLBACK_BOUNDS.z[1]],
        },
      );
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const onContextMenu = useCallback(
    (e: React.MouseEvent) => e.preventDefault(),
    [],
  );

  const views = useMemo(() => new OrbitView({id: "orbit"}), []);
  const controller = useMemo(
    () => ({
      dragMode: "rotate" as const,
      dragPan: true,
      dragRotate: true,
    }),
    [],
  );

  const initialViewState = useMemo(
    () => ({
      target: [0, 12, 0] as [number, number, number],
      zoom: -1.2,
    }),
    [],
  );

  // Capping DPR is one of the biggest GPU wins for 3D.
  const useDevicePixels = useMemo(() => 1, []);

  const devices = useMemo(() => {
    if (!scatterBounds) return [];
    return buildStressDevices(scatterBounds);
  }, [scatterBounds]);

  const layers = useMemo(() => {
    const building = new ScenegraphLayer({
      id: "long-room",
      data: [{}],
      scenegraph: SCENEGRAPH_URL,
      sizeScale: 1,
      getPosition: () => [0, 0, 0],
      getOrientation: () => [0, 0, 0],
      _lighting: "pbr",
      _animations: {"*": {playing: true}},
      onError: err => {
        console.error(err);
        setError(err instanceof Error ? err.message : String(err));
      },
    });

    const devicesLayer = new IconLayer<DeviceDatum>({
      id: "devices-1000",
      coordinateSystem: COORDINATE_SYSTEM.CARTESIAN,
      billboard: true,
      data: devices,
      sizeUnits: "pixels",
      sizeScale: 1,
      // Fixed screen size: do not cap with sizeMaxPixels (was 64) or icons appear to shrink when zooming.
      getSize: () => 16,
      sizeMinPixels: 16,
      getColor: () => [255, 255, 255, 255],
      getIcon: d => DEVICE_ICON_DEF[d.kind],
      getPosition: d => d.position,
      pickable: false,
      // Stress-test visibility: don't let the building occlude icons.
      parameters: {depthCompare: "always", depthWriteEnabled: false},
      onIconError: ctx => console.warn("Icon load error", ctx),
    });

    return [building, devicesLayer];
  }, [devices]);

  if (error) {
    return <div style={ERROR_STYLE}>Error loading model: {error}</div>;
  }

  return (
    <div style={ROOT_STYLE} onContextMenu={onContextMenu}>
      <DeckGL
        views={views}
        controller={controller}
        layers={layers}
        useDevicePixels={useDevicePixels}
        _animate
        deviceProps={{
          powerPreference: "high-performance",
          webgl: {
            antialias: false,
            depth: true,
            alpha: false,
          },
        }}
        initialViewState={initialViewState}
      />
    </div>
  );
};
