"use client";

import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import {
  TASK_COLORS,
  FALLBACK_COLOR,
  confidenceColor,
  stateColor,
  subjectColor,
} from "@/lib/colors";
import { passesFilters, useExplorer } from "@/lib/store";
import type { ColorMode, Dataset, Sample } from "@/lib/types";

const POINT_SHADER = {
  vertex: /* glsl */ `
    attribute vec3 aColor;
    attribute float aSize;
    attribute float aAlpha;
    attribute float aHalo;
    uniform float uPixelRatio;
    uniform float uTime;
    uniform float uSizeK;
    varying vec3 vColor;
    varying float vAlpha;
    varying float vHalo;
    void main() {
      vColor = aColor;
      vAlpha = aAlpha;
      vHalo = aHalo;
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      gl_Position = projectionMatrix * mv;
      float pulse = 1.0 + vHalo * 0.28 * sin(uTime * 3.4);
      // gl_PointSize is in device pixels. uSizeK is derived from the corpus
      // radius so a base point is ~4 CSS px once the camera has framed the
      // cloud, whatever scale the projection came out at.
      gl_PointSize = aSize * pulse * uPixelRatio * (uSizeK / -mv.z);
    }
  `,
  fragment: /* glsl */ `
    varying vec3 vColor;
    varying float vAlpha;
    varying float vHalo;
    void main() {
      vec2 uv = gl_PointCoord - 0.5;
      float d = length(uv);
      if (d > 0.5) discard;
      // Dense core with a soft corona — reads as a light source at any zoom.
      float core = smoothstep(0.5, 0.06, d);
      float corona = smoothstep(0.5, 0.24, d);
      float ring = vHalo * smoothstep(0.5, 0.42, d) * smoothstep(0.34, 0.42, d) * 3.0;
      vec3 col = mix(vColor, mix(vColor, vec3(1.0), 0.55), core * 0.7) + ring;
      float a = (corona * 0.32 + core * 0.85 + ring) * vAlpha;
      if (a < 0.004) discard;
      gl_FragColor = vec4(col, a);
    }
  `,
};

function colorFor(
  s: Sample,
  mode: ColorMode,
  data: Dataset,
  representation: string,
): string {
  switch (mode) {
    case "task":
      return TASK_COLORS[s.task] ?? FALLBACK_COLOR;
    case "state": {
      const task = data.tasks.find((t) => t.key === s.task);
      const idx = task ? task.states.indexOf(s.state) : 0;
      return stateColor(s.state, s.task, Math.max(0, idx));
    }
    case "subject":
      return subjectColor(data.subjects.indexOf(s.subject), data.subjects.length);
    case "confidence":
      return confidenceColor(s.decode[representation]?.conf ?? s.conf);
    case "error":
      return (s.decode[representation]?.correct ?? s.correct) ? "#2a3340" : "#d95926";
    default:
      return FALLBACK_COLOR;
  }
}

function PointCloud() {
  const data = useExplorer((s) => s.data)!;
  const colorMode = useExplorer((s) => s.colorMode);
  const representation = useExplorer((s) => s.representation);
  const projection = useExplorer((s) => s.projection);
  const filters = useExplorer((s) => s.filters);
  const selectedId = useExplorer((s) => s.selectedId);
  const hoveredId = useExplorer((s) => s.hoveredId);
  const clusterIds = useExplorer((s) => s.clusterIds);
  const select = useExplorer((s) => s.select);
  const hover = useExplorer((s) => s.hover);

  const pointsRef = useRef<THREE.Points>(null);
  const { size, viewport } = useThree();

  const samples = data.samples;
  const n = samples.length;

  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    g.setAttribute("aColor", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    g.setAttribute("aSize", new THREE.BufferAttribute(new Float32Array(n), 1));
    g.setAttribute("aAlpha", new THREE.BufferAttribute(new Float32Array(n), 1));
    g.setAttribute("aHalo", new THREE.BufferAttribute(new Float32Array(n), 1));
    return g;
  }, [n]);

  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: POINT_SHADER.vertex,
        fragmentShader: POINT_SHADER.fragment,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        uniforms: { uPixelRatio: { value: 1 }, uTime: { value: 0 }, uSizeK: { value: 16 } },
      }),
    [],
  );

  // Positions follow the projection toggle, and animate between them.
  const targets = useMemo(() => {
    const t = new Float32Array(n * 3);
    samples.forEach((s, i) => {
      const p = projection === "pca" ? s.xyzPca : s.xyz;
      t.set([p[0] * 0.1, p[1] * 0.1, p[2] * 0.1], i * 3);
    });
    return t;
  }, [samples, projection, n]);

  // Point size tracks the extent of the current projection.
  useEffect(() => {
    let r = 0;
    for (let i = 0; i < targets.length; i += 3) {
      r = Math.max(r, Math.hypot(targets[i], targets[i + 1], targets[i + 2]));
    }
    // TRIBE's states separate cleanly, so each cluster occupies a small
    // fraction of the corpus radius. Scaling point size off that radius is
    // what makes a cluster read as a mass rather than as dust.
    material.uniforms.uSizeK.value = Math.max(4, r * 4.2);
  }, [targets, material]);

  const initialised = useRef(false);
  useEffect(() => {
    if (initialised.current) return;
    const pos = geometry.getAttribute("position") as THREE.BufferAttribute;
    pos.copyArray(targets);
    pos.needsUpdate = true;
    initialised.current = true;
  }, [geometry, targets]);

  // Appearance: colour, size and prominence all derive from the current
  // selection so that "nearby representations illuminate" is literal.
  useEffect(() => {
    const colorAttr = geometry.getAttribute("aColor") as THREE.BufferAttribute;
    const sizeAttr = geometry.getAttribute("aSize") as THREE.BufferAttribute;
    const alphaAttr = geometry.getAttribute("aAlpha") as THREE.BufferAttribute;
    const haloAttr = geometry.getAttribute("aHalo") as THREE.BufferAttribute;

    const cluster = new Set(clusterIds);
    const hasSelection = selectedId !== null;
    const c = new THREE.Color();

    for (let i = 0; i < n; i++) {
      const s = samples[i];
      const visible = passesFilters(s, filters, representation);
      c.set(colorFor(s, colorMode, data, representation));
      colorAttr.setXYZ(i, c.r, c.g, c.b);

      const isSelected = s.id === selectedId;
      const isHovered = s.id === hoveredId;
      const inCluster = cluster.has(s.id);

      let size = 2.6 + (s.decode[representation]?.conf ?? s.conf) * 1.6;
      let alpha = visible ? 0.86 : 0.045;

      if (hasSelection && visible) {
        if (isSelected) {
          size *= 2.5;
          alpha = 1;
        } else if (inCluster) {
          size *= 1.7;
          alpha = 1;
        } else {
          alpha = 0.3;
        }
      }
      if (isHovered) {
        size *= 1.9;
        alpha = Math.max(alpha, 0.95);
      }

      sizeAttr.setX(i, size);
      alphaAttr.setX(i, alpha);
      haloAttr.setX(i, isSelected ? 1 : inCluster && hasSelection ? 0.35 : 0);
    }

    colorAttr.needsUpdate = true;
    sizeAttr.needsUpdate = true;
    alphaAttr.needsUpdate = true;
    haloAttr.needsUpdate = true;
  }, [
    geometry,
    samples,
    n,
    colorMode,
    representation,
    filters,
    selectedId,
    hoveredId,
    clusterIds,
    data,
  ]);

  useFrame((state, delta) => {
    material.uniforms.uPixelRatio.value = Math.min(2, state.gl.getPixelRatio());
    material.uniforms.uTime.value = state.clock.elapsedTime;

    // Ease positions toward the current projection rather than snapping —
    // the morph is what shows the two projections are the same points.
    const pos = geometry.getAttribute("position") as THREE.BufferAttribute;
    const arr = pos.array as Float32Array;
    let moved = false;
    const k = Math.min(1, delta * 3.2);
    for (let i = 0; i < arr.length; i++) {
      const d = targets[i] - arr[i];
      if (Math.abs(d) > 0.0015) {
        arr[i] += d * k;
        moved = true;
      }
    }
    if (moved) pos.needsUpdate = true;
  });

  const onMove = (e: ThreeEvent<PointerEvent>) => {
    const idx = e.index;
    if (idx === undefined) return;
    const s = samples[idx];
    if (!passesFilters(s, filters, representation)) return;
    e.stopPropagation();
    hover(s.id);
    document.body.style.cursor = "pointer";
  };

  return (
    <points
      ref={pointsRef}
      geometry={geometry}
      material={material}
      onPointerMove={onMove}
      onPointerOut={() => {
        hover(null);
        document.body.style.cursor = "auto";
      }}
      onClick={(e: ThreeEvent<MouseEvent>) => {
        if (e.index === undefined) return;
        const s = samples[e.index];
        if (!passesFilters(s, filters, representation)) return;
        e.stopPropagation();
        select(s.id);
      }}
    />
  );
}

/** Similarity links from the selected window to its nearest neural memories. */
function NeighborLinks() {
  const data = useExplorer((s) => s.data)!;
  const selectedId = useExplorer((s) => s.selectedId);
  const showLinks = useExplorer((s) => s.showLinks);
  const projection = useExplorer((s) => s.projection);
  const ref = useRef<THREE.LineSegments>(null);

  const { positions, alphas, count } = useMemo(() => {
    const empty = { positions: new Float32Array(0), alphas: new Float32Array(0), count: 0 };
    if (!selectedId || !showLinks) return empty;
    const byId = new Map(data.samples.map((s) => [s.id, s]));
    const origin = byId.get(selectedId);
    if (!origin) return empty;

    const links = origin.neighbors.slice(0, 12);
    const pos = new Float32Array(links.length * 6);
    const alp = new Float32Array(links.length * 2);
    const at = (s: Sample) => {
      const p = projection === "pca" ? s.xyzPca : s.xyz;
      return [p[0] * 0.1, p[1] * 0.1, p[2] * 0.1] as const;
    };
    links.forEach((n, i) => {
      const target = byId.get(n.id);
      if (!target) return;
      pos.set(at(origin), i * 6);
      pos.set(at(target), i * 6 + 3);
      alp[i * 2] = 1;
      alp[i * 2 + 1] = Math.max(0.15, n.sim);
    });
    return { positions: pos, alphas: alp, count: links.length };
  }, [data, selectedId, showLinks, projection]);

  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        uniforms: { uTime: { value: 0 } },
        vertexShader: /* glsl */ `
          attribute float aAlpha;
          uniform float uTime;
          varying float vAlpha;
          void main() {
            vAlpha = aAlpha * (0.55 + 0.45 * sin(uTime * 2.0 + aAlpha * 6.0));
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }
        `,
        fragmentShader: /* glsl */ `
          varying float vAlpha;
          void main() { gl_FragColor = vec4(0.62, 0.68, 0.95, vAlpha * 0.5); }
        `,
      }),
    [],
  );

  useFrame((state) => {
    material.uniforms.uTime.value = state.clock.elapsedTime;
  });

  if (count === 0) return null;

  return (
    <lineSegments ref={ref} material={material}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
        <bufferAttribute attach="attributes-aAlpha" args={[alphas, 1]} />
      </bufferGeometry>
    </lineSegments>
  );
}

/**
 * Frames the whole cloud on mount and whenever the projection changes.
 * UMAP and PCA put the corpus at very different scales, so a fixed camera
 * distance would leave one of them off-screen.
 */
function FitCamera({ controls }: { controls: React.MutableRefObject<any> }) {
  const data = useExplorer((s) => s.data)!;
  const projection = useExplorer((s) => s.projection);
  const { camera, size, scene } = useThree();

  useEffect(() => {
    const pts = data.samples.map((s) => (projection === "pca" ? s.xyzPca : s.xyz));
    const centre = new THREE.Vector3();
    for (const p of pts) centre.add(new THREE.Vector3(p[0] * 0.1, p[1] * 0.1, p[2] * 0.1));
    centre.divideScalar(Math.max(1, pts.length));

    let radius = 0;
    for (const p of pts) {
      radius = Math.max(
        radius,
        centre.distanceTo(new THREE.Vector3(p[0] * 0.1, p[1] * 0.1, p[2] * 0.1)),
      );
    }

    const persp = camera as THREE.PerspectiveCamera;
    const vFov = (persp.fov * Math.PI) / 180;
    const hFov = 2 * Math.atan(Math.tan(vFov / 2) * (size.width / Math.max(1, size.height)));
    // Fit on whichever axis is tighter, with headroom for the floating panels.
    const dist = (radius * 1.1) / Math.tan(Math.min(vFov, hFov) / 2);

    const dir = new THREE.Vector3(0.55, 0.38, 0.74).normalize();
    camera.position.copy(centre).add(dir.multiplyScalar(dist));
    persp.far = dist * 4;
    persp.updateProjectionMatrix();
    scene.fog = new THREE.Fog("#08080b", dist * 0.75, dist * 2.3);
    if (controls.current) {
      controls.current.target.copy(centre);
      controls.current.maxDistance = dist * 2.4;
      controls.current.update();
    }
  }, [data, projection, camera, size.width, size.height, controls]);

  return null;
}

/** Smoothly flies the camera to a selected point without losing orientation. */
function CameraDirector({ controls }: { controls: React.MutableRefObject<any> }) {
  const focusRequest = useExplorer((s) => s.focusRequest);
  const data = useExplorer((s) => s.data)!;
  const { camera } = useThree();

  // Clamp the approach relative to the corpus extent: close enough that the
  // cluster fills the frame, far enough that you can still see where you are.
  const radius = useMemo(() => {
    let r = 0;
    for (const s of data.samples) {
      r = Math.max(r, Math.hypot(s.xyz[0], s.xyz[1], s.xyz[2]) * 0.1);
    }
    return Math.max(1, r);
  }, [data]);
  const target = useRef(new THREE.Vector3());
  const desired = useRef(new THREE.Vector3());
  const active = useRef(false);

  useEffect(() => {
    if (!focusRequest) return;
    const [x, y, z] = focusRequest.xyz;
    target.current.set(x * 0.1, y * 0.1, z * 0.1);
    // Approach along the current view direction so the scene never spins.
    const dir = camera.position.clone().sub(controls.current?.target ?? new THREE.Vector3());
    const dist = THREE.MathUtils.clamp(dir.length(), radius * 1.1, radius * 2.2);
    desired.current.copy(target.current).add(dir.normalize().multiplyScalar(dist));
    active.current = true;
  }, [focusRequest, camera, controls, radius]);

  useFrame((_, delta) => {
    if (!active.current || !controls.current) return;
    const k = Math.min(1, delta * 2.6);
    camera.position.lerp(desired.current, k);
    controls.current.target.lerp(target.current, k);
    controls.current.update();
    if (camera.position.distanceTo(desired.current) < 0.05) active.current = false;
  });

  return null;
}

function Scene() {
  const controls = useRef<any>(null);
  return (
    <>
      <PointCloud />
      <NeighborLinks />
      <FitCamera controls={controls} />
      <CameraDirector controls={controls} />
      <OrbitControls
        ref={controls}
        enableDamping
        dampingFactor={0.075}
        rotateSpeed={0.55}
        zoomSpeed={0.75}
        panSpeed={0.7}
        minDistance={1.5}
        maxDistance={200}
        makeDefault
      />
    </>
  );
}

export default function LatentScene() {
  const hover = useExplorer((s) => s.hover);
  const select = useExplorer((s) => s.select);

  return (
    <Canvas
      camera={{ position: [26, 18, 35], fov: 42, near: 0.1, far: 600 }}
      dpr={[1, 2]}
      gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
      raycaster={{ params: { Points: { threshold: 0.16 } } as any }}
      onPointerMissed={() => {
        hover(null);
        select(null);
      }}
      className="!absolute inset-0"
    >
      <color attach="background" args={["#08080b"]} />
      <Scene />
    </Canvas>
  );
}
