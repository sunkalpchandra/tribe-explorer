"use client";

import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useMemo, useRef } from "react";
import * as THREE from "three";

/**
 * The landing-page background: a slowly drifting field of latent points with
 * transient links between near neighbours.
 *
 * It is the same visual grammar as the Latent Space view — glowing points,
 * faint connective structure — at a fraction of the density, so the landing
 * page reads as a preview of the tool rather than as decoration.
 */

const COUNT = 1400;
const LINKS = 260;
const RADIUS = 46;

function Field({ pointer }: { pointer: React.MutableRefObject<[number, number]> }) {
  const points = useRef<THREE.Points>(null);
  const links = useRef<THREE.LineSegments>(null);
  const { viewport } = useThree();

  const { positions, sizes, seeds, linkPositions, linkAlpha } = useMemo(() => {
    // Three loose lobes — the field should suggest cluster structure, not noise.
    const lobes: [number, number, number][] = [
      [-16, 4, -6],
      [14, -2, 4],
      [2, 12, -14],
    ];
    const pos = new Float32Array(COUNT * 3);
    const siz = new Float32Array(COUNT);
    const sed = new Float32Array(COUNT);

    for (let i = 0; i < COUNT; i++) {
      const lobe = lobes[i % lobes.length];
      const spread = 9 + Math.random() * 13;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = spread * Math.cbrt(Math.random());
      const x = lobe[0] + r * Math.sin(phi) * Math.cos(theta);
      const y = lobe[1] + r * Math.sin(phi) * Math.sin(theta) * 0.7;
      const z = lobe[2] + r * Math.cos(phi);
      const scale = Math.min(1, RADIUS / (Math.hypot(x, y, z) + 1e-6));
      pos.set([x * scale, y * scale, z * scale], i * 3);
      siz[i] = 0.55 + Math.random() * 1.5;
      sed[i] = Math.random() * Math.PI * 2;
    }

    // Link nearby points — sampled once, so the structure is stable while the
    // whole field rotates.
    const lp = new Float32Array(LINKS * 6);
    const la = new Float32Array(LINKS * 2);
    let placed = 0;
    let guard = 0;
    while (placed < LINKS && guard < LINKS * 60) {
      guard++;
      const a = (Math.random() * COUNT) | 0;
      const b = (Math.random() * COUNT) | 0;
      if (a === b) continue;
      const dx = pos[a * 3] - pos[b * 3];
      const dy = pos[a * 3 + 1] - pos[b * 3 + 1];
      const dz = pos[a * 3 + 2] - pos[b * 3 + 2];
      const dist = Math.hypot(dx, dy, dz);
      if (dist > 9) continue;
      lp.set([pos[a * 3], pos[a * 3 + 1], pos[a * 3 + 2]], placed * 6);
      lp.set([pos[b * 3], pos[b * 3 + 1], pos[b * 3 + 2]], placed * 6 + 3);
      const alpha = 1 - dist / 9;
      la[placed * 2] = alpha;
      la[placed * 2 + 1] = alpha;
      placed++;
    }
    return { positions: pos, sizes: siz, seeds: sed, linkPositions: lp, linkAlpha: la };
  }, []);

  const pointsMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        uniforms: { uTime: { value: 0 }, uScale: { value: 1 } },
        vertexShader: /* glsl */ `
          attribute float aSize;
          attribute float aSeed;
          uniform float uTime;
          uniform float uScale;
          varying float vFade;
          void main() {
            vec3 p = position;
            p.y += sin(uTime * 0.32 + aSeed) * 0.7;
            p.x += cos(uTime * 0.24 + aSeed * 1.7) * 0.5;
            vec4 mv = modelViewMatrix * vec4(p, 1.0);
            gl_Position = projectionMatrix * mv;
            gl_PointSize = aSize * uScale * (150.0 / -mv.z) * 1.9;
            vFade = 0.45 + 0.55 * (0.5 + 0.5 * sin(uTime * 0.7 + aSeed * 2.3));
          }
        `,
        fragmentShader: /* glsl */ `
          varying float vFade;
          void main() {
            vec2 uv = gl_PointCoord - 0.5;
            float d = length(uv);
            if (d > 0.5) discard;
            float core = smoothstep(0.5, 0.0, d);
            float glow = pow(core, 3.0);
            vec3 tint = mix(vec3(0.42, 0.47, 0.78), vec3(0.78, 0.84, 1.0), glow);
            gl_FragColor = vec4(tint, glow * vFade * 1.35);
          }
        `,
      }),
    [],
  );

  const linksMaterial = useMemo(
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
            vAlpha = aAlpha * (0.25 + 0.35 * (0.5 + 0.5 * sin(uTime * 0.5 + position.x * 0.14)));
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }
        `,
        fragmentShader: /* glsl */ `
          varying float vAlpha;
          void main() {
            gl_FragColor = vec4(0.44, 0.49, 0.83, vAlpha * 0.5);
          }
        `,
      }),
    [],
  );

  useFrame((state, delta) => {
    const t = state.clock.elapsedTime;
    pointsMaterial.uniforms.uTime.value = t;
    pointsMaterial.uniforms.uScale.value = Math.min(1.35, viewport.width / 26);
    linksMaterial.uniforms.uTime.value = t;

    // Parallax: the field leans toward the cursor, and keeps turning without it.
    const [px, py] = pointer.current;
    for (const ref of [points, links]) {
      const obj = ref.current;
      if (!obj) continue;
      obj.rotation.y += delta * 0.045;
      obj.rotation.x += (py * 0.22 - obj.rotation.x) * Math.min(1, delta * 1.6);
      obj.rotation.z += (px * 0.1 - obj.rotation.z) * Math.min(1, delta * 1.6);
    }
  });

  return (
    <group>
      <points ref={points} material={pointsMaterial}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[positions, 3]} />
          <bufferAttribute attach="attributes-aSize" args={[sizes, 1]} />
          <bufferAttribute attach="attributes-aSeed" args={[seeds, 1]} />
        </bufferGeometry>
      </points>
      <lineSegments ref={links} material={linksMaterial}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[linkPositions, 3]} />
          <bufferAttribute attach="attributes-aAlpha" args={[linkAlpha, 1]} />
        </bufferGeometry>
      </lineSegments>
    </group>
  );
}

export default function NeuralField() {
  const pointer = useRef<[number, number]>([0, 0]);

  return (
    <div
      className="absolute inset-0"
      onPointerMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        pointer.current = [
          ((e.clientX - r.left) / r.width) * 2 - 1,
          ((e.clientY - r.top) / r.height) * 2 - 1,
        ];
      }}
      aria-hidden
    >
      <Canvas
        camera={{ position: [0, 0, 62], fov: 45 }}
        dpr={[1, 1.8]}
        gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
      >
        <Field pointer={pointer} />
      </Canvas>
    </div>
  );
}
