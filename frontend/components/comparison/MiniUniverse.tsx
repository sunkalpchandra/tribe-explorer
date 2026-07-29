"use client";

import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import { TASK_COLORS, confidenceColor, subjectColor } from "@/lib/colors";
import { useExplorer } from "@/lib/store";

/**
 * One representation's latent universe, rendered small enough to sit beside
 * another. Same projection pipeline as the main view, so the shapes are
 * comparable — the differences on screen are differences in the embeddings.
 */
function Cloud({
  positions,
  colors,
  spin,
}: {
  positions: Float32Array;
  colors: Float32Array;
  spin: boolean;
}) {
  const ref = useRef<THREE.Points>(null);
  const { camera, size } = useThree();

  // Each representation lands at its own scale, so frame it rather than
  // assuming a fixed camera distance.
  const radius = useMemo(() => {
    let r = 0;
    for (let i = 0; i < positions.length; i += 3) {
      r = Math.max(r, Math.hypot(positions[i], positions[i + 1], positions[i + 2]));
    }
    return Math.max(1, r);
  }, [positions]);

  useEffect(() => {
    const persp = camera as THREE.PerspectiveCamera;
    const vFov = (persp.fov * Math.PI) / 180;
    const hFov = 2 * Math.atan(Math.tan(vFov / 2) * (size.width / Math.max(1, size.height)));
    const dist = (radius * 1.15) / Math.tan(Math.min(vFov, hFov) / 2);
    camera.position.set(0.5, 0.34, 0.79).multiplyScalar(dist);
    camera.lookAt(0, 0, 0);
    persp.far = dist * 4;
    persp.updateProjectionMatrix();
  }, [camera, radius, size.width, size.height]);

  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        uniforms: { uPixelRatio: { value: 1 }, uSizeK: { value: 18 } },
        vertexShader: /* glsl */ `
          attribute vec3 aColor;
          uniform float uPixelRatio;
          uniform float uSizeK;
          varying vec3 vColor;
          void main() {
            vColor = aColor;
            vec4 mv = modelViewMatrix * vec4(position, 1.0);
            gl_Position = projectionMatrix * mv;
            gl_PointSize = 2.4 * uPixelRatio * (uSizeK / -mv.z);
          }
        `,
        fragmentShader: /* glsl */ `
          varying vec3 vColor;
          void main() {
            float d = length(gl_PointCoord - 0.5);
            if (d > 0.5) discard;
            float core = smoothstep(0.5, 0.05, d);
            gl_FragColor = vec4(mix(vColor, vec3(1.0), core * 0.45), core * 0.8);
          }
        `,
      }),
    [],
  );

  useFrame((state, delta) => {
    material.uniforms.uPixelRatio.value = Math.min(2, state.gl.getPixelRatio());
    material.uniforms.uSizeK.value = radius * 3.4;
    if (spin && ref.current) ref.current.rotation.y += delta * 0.12;
  });

  return (
    <points ref={ref} material={material}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
        <bufferAttribute attach="attributes-aColor" args={[colors, 3]} />
      </bufferGeometry>
    </points>
  );
}

export default function MiniUniverse({
  representation,
  colorBy = "task",
  spin = true,
  interactive = false,
}: {
  representation: string;
  colorBy?: "task" | "subject" | "confidence";
  spin?: boolean;
  interactive?: boolean;
}) {
  const data = useExplorer((s) => s.data)!;

  const { positions, colors } = useMemo(() => {
    const proj = data.comparisonProjections[representation] ?? [];
    const n = proj.length;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    const c = new THREE.Color();
    // Centre on the cloud's own centroid — each projection lands wherever UMAP
    // put it, and an off-centre cloud reads as a framing bug.
    const mean = [0, 0, 0];
    for (const p of proj) for (let k = 0; k < 3; k++) mean[k] += p[k] / Math.max(1, n);
    for (let i = 0; i < n; i++) {
      const p = proj[i];
      pos.set(
        [(p[0] - mean[0]) * 0.08, (p[1] - mean[1]) * 0.08, (p[2] - mean[2]) * 0.08],
        i * 3,
      );
      const s = data.samples[i];
      const hex =
        colorBy === "subject"
          ? subjectColor(data.subjects.indexOf(s.subject), data.subjects.length)
          : colorBy === "confidence"
            ? confidenceColor(s.decode[representation]?.conf ?? s.conf)
            : (TASK_COLORS[s.task] ?? "#5c5c6b");
      c.set(hex);
      col.set([c.r, c.g, c.b], i * 3);
    }
    return { positions: pos, colors: col };
  }, [data, representation, colorBy]);

  return (
    <Canvas
      camera={{ position: [9, 6, 11], fov: 42 }}
      dpr={[1, 1.75]}
      gl={{ antialias: true, alpha: true }}
      className="!absolute inset-0"
    >
      <Cloud positions={positions} colors={colors} spin={spin && !interactive} />
      {interactive && (
        <OrbitControls enableDamping dampingFactor={0.08} enablePan={false} minDistance={4} maxDistance={30} />
      )}
    </Canvas>
  );
}
