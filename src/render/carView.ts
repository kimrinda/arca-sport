import * as THREE from "three";
import type { CarState } from "../sim/car.js";

interface LoftSection {
  x: number;
  halfWidth: number;
  bottom: number;
  mid: number;
  top: number;
}

function loftGeometry(sections: LoftSection[]): THREE.BufferGeometry {
  const ring: Array<[number, number]> = [
    [-1, 0], [-1, 0.48], [-0.84, 0.92], [0, 1], [0.84, 0.92], [1, 0.48], [1, 0], [0, -0.04]
  ];
  const positions: number[] = [];
  const indices: number[] = [];
  for (const section of sections) {
    for (const [side, heightMix] of ring) {
      const y = heightMix <= 0
        ? section.bottom + heightMix * 0.2
        : section.bottom + (section.top - section.bottom) * heightMix;
      const midBoost = Math.abs(heightMix - 0.48) < 0.01 ? section.mid : 0;
      positions.push(section.x, y + midBoost, side * section.halfWidth);
    }
  }
  const ringSize = ring.length;
  for (let s = 0; s < sections.length - 1; s++) {
    for (let i = 0; i < ringSize; i++) {
      const a = s * ringSize + i;
      const b = s * ringSize + ((i + 1) % ringSize);
      const c = (s + 1) * ringSize + i;
      const d = (s + 1) * ringSize + ((i + 1) % ringSize);
      indices.push(a, c, b, b, c, d);
    }
  }
  for (const end of [0, sections.length - 1]) {
    const centerIndex = positions.length / 3;
    const section = sections[end];
    positions.push(section.x, (section.bottom + section.top) / 2, 0);
    for (let i = 0; i < ringSize; i++) {
      const a = end * ringSize + i;
      const b = end * ringSize + ((i + 1) % ringSize);
      if (end === 0) indices.push(centerIndex, b, a);
      else indices.push(centerIndex, a, b);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

export class CarView {
  readonly group = new THREE.Group();
  readonly blobShadow: THREE.Mesh;
  private body = new THREE.Group();
  private wheelSteer: THREE.Group[] = [];
  private wheelSpin: THREE.Group[] = [];
  private brakeMaterial: THREE.MeshStandardMaterial;
  private headlightMaterial: THREE.MeshStandardMaterial;
  private ghost: boolean;

  constructor(ghost = false) {
    this.ghost = ghost;
    const paint = ghost
      ? new THREE.MeshStandardMaterial({ color: 0x9fd8e8, transparent: true, opacity: 0.34, roughness: 0.4, depthWrite: false })
      : new THREE.MeshPhysicalMaterial({
          color: 0xc7432f,
          roughness: 0.27,
          metalness: 0.18,
          clearcoat: 0.72,
          clearcoatRoughness: 0.22
        });
    const dark = ghost ? paint : new THREE.MeshStandardMaterial({ color: 0x171b1e, roughness: 0.58, metalness: 0.22 });
    const glass = ghost ? paint : new THREE.MeshPhysicalMaterial({
      color: 0x18333e,
      roughness: 0.12,
      metalness: 0.1,
      transparent: true,
      opacity: 0.88,
      clearcoat: 0.8
    });
    const accent = ghost ? paint : new THREE.MeshStandardMaterial({ color: 0xf2c14e, roughness: 0.38, metalness: 0.25 });
    this.brakeMaterial = new THREE.MeshStandardMaterial({ color: 0x5c1111, emissive: 0xff2a22, emissiveIntensity: 0.7, roughness: 0.35 });
    this.headlightMaterial = new THREE.MeshStandardMaterial({ color: 0xfff2c4, emissive: 0xffdf8a, emissiveIntensity: 1.5, roughness: 0.25 });
    if (ghost) {
      this.brakeMaterial = paint as THREE.MeshStandardMaterial;
      this.headlightMaterial = paint as THREE.MeshStandardMaterial;
    }

    const shell = new THREE.Mesh(loftGeometry([
      { x: -2.28, halfWidth: 0.78, bottom: 0.30, mid: 0.02, top: 0.82 },
      { x: -1.95, halfWidth: 0.93, bottom: 0.20, mid: 0.03, top: 0.88 },
      { x: -1.15, halfWidth: 0.96, bottom: 0.17, mid: 0.02, top: 0.82 },
      { x: -0.15, halfWidth: 0.92, bottom: 0.16, mid: 0.01, top: 0.78 },
      { x: 0.85, halfWidth: 0.94, bottom: 0.16, mid: 0.02, top: 0.74 },
      { x: 1.62, halfWidth: 0.92, bottom: 0.18, mid: 0.02, top: 0.68 },
      { x: 2.16, halfWidth: 0.82, bottom: 0.24, mid: 0.01, top: 0.60 },
      { x: 2.34, halfWidth: 0.66, bottom: 0.32, mid: 0, top: 0.54 }
    ]), paint);
    shell.castShadow = !ghost;
    shell.receiveShadow = false;
    this.body.add(shell);

    const cabin = new THREE.Mesh(loftGeometry([
      { x: -1.28, halfWidth: 0.58, bottom: 0.76, mid: 0, top: 1.02 },
      { x: -0.82, halfWidth: 0.72, bottom: 0.74, mid: 0.01, top: 1.20 },
      { x: 0.05, halfWidth: 0.74, bottom: 0.73, mid: 0.01, top: 1.23 },
      { x: 0.72, halfWidth: 0.66, bottom: 0.72, mid: 0, top: 1.08 },
      { x: 1.08, halfWidth: 0.48, bottom: 0.70, mid: 0, top: 0.84 }
    ]), glass);
    cabin.castShadow = !ghost;
    this.body.add(cabin);

    const addBox = (
      size: [number, number, number],
      position: [number, number, number],
      material: THREE.Material,
      rotation: [number, number, number] = [0, 0, 0]
    ) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material);
      mesh.position.set(...position);
      mesh.rotation.set(...rotation);
      mesh.castShadow = !ghost;
      this.body.add(mesh);
      return mesh;
    };

    // Original Arunika S2 details: deep splitter, hood vents, center stripe,
    // rear wing, diffuser, mirrors, and full width light signatures.
    addBox([0.72, 0.12, 1.78], [2.08, 0.20, 0], dark);
    addBox([0.16, 0.34, 1.42], [2.31, 0.43, 0], dark);
    addBox([0.62, 0.045, 0.34], [1.42, 0.715, -0.42], dark, [0, 0, -0.035]);
    addBox([0.62, 0.045, 0.34], [1.42, 0.715, 0.42], dark, [0, 0, -0.035]);
    addBox([3.25, 0.035, 0.24], [0.28, 0.825, 0], accent, [0, 0, -0.018]);
    addBox([1.15, 0.035, 0.24], [-0.35, 1.245, 0], accent);
    addBox([0.16, 0.13, 1.58], [2.34, 0.58, 0], this.headlightMaterial);
    addBox([0.14, 0.14, 1.62], [-2.31, 0.68, 0], this.brakeMaterial);
    addBox([0.52, 0.10, 1.86], [-2.18, 1.16, 0], dark, [0, 0, 0.10]);
    addBox([0.12, 0.42, 0.10], [-2.05, 0.94, -0.62], dark, [0, 0, -0.18]);
    addBox([0.12, 0.42, 0.10], [-2.05, 0.94, 0.62], dark, [0, 0, -0.18]);
    addBox([0.62, 0.20, 1.58], [-2.18, 0.28, 0], dark);
    for (const z of [-0.52, -0.18, 0.18, 0.52]) addBox([0.42, 0.30, 0.055], [-2.34, 0.28, z], dark);
    for (const side of [-1, 1]) {
      addBox([1.55, 0.16, 0.10], [0.05, 0.25, side * 0.94], dark);
      addBox([0.34, 0.10, 0.22], [0.72, 0.94, side * 0.88], paint);
      addBox([0.08, 0.20, 0.08], [0.62, 0.84, side * 0.78], dark);
      const exhaust = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.085, 0.28, 10), ghost ? paint : new THREE.MeshStandardMaterial({ color: 0x9aa0a3, metalness: 0.85, roughness: 0.28 }));
      exhaust.rotation.z = Math.PI / 2;
      exhaust.position.set(-2.42, 0.34, side * 0.48);
      this.body.add(exhaust);
    }

    const tireMaterial = ghost ? paint : new THREE.MeshStandardMaterial({ color: 0x111315, roughness: 0.92 });
    const rimMaterial = ghost ? paint : new THREE.MeshStandardMaterial({ color: 0xd7c58f, roughness: 0.32, metalness: 0.72 });
    const wheelPositions: Array<[number, number, boolean]> = [
      [1.36, -0.82, true], [1.36, 0.82, true], [-1.36, -0.84, false], [-1.36, 0.84, false]
    ];
    for (const [x, z, steered] of wheelPositions) {
      const steerGroup = new THREE.Group();
      steerGroup.position.set(x, 0.34, z);
      steerGroup.userData.steered = steered;
      const spinGroup = new THREE.Group();
      const tire = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.34, 0.29, 20), tireMaterial);
      tire.rotation.x = Math.PI / 2;
      tire.castShadow = !ghost;
      spinGroup.add(tire);
      const rim = new THREE.Mesh(new THREE.CylinderGeometry(0.205, 0.205, 0.305, 14), rimMaterial);
      rim.rotation.x = Math.PI / 2;
      spinGroup.add(rim);
      for (let i = 0; i < 5; i++) {
        const spoke = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.34, 0.318), rimMaterial);
        spoke.rotation.z = (i / 5) * Math.PI * 2;
        spinGroup.add(spoke);
      }
      steerGroup.add(spinGroup);
      this.body.add(steerGroup);
      this.wheelSteer.push(steerGroup);
      this.wheelSpin.push(spinGroup);
    }

    this.group.add(this.body);
    this.blobShadow = new THREE.Mesh(
      new THREE.PlaneGeometry(5.1, 2.45),
      new THREE.MeshBasicMaterial({ color: 0x071015, transparent: true, opacity: ghost ? 0.12 : 0.30, depthWrite: false })
    );
    this.blobShadow.rotation.x = -Math.PI / 2;
    this.blobShadow.renderOrder = 2;
  }

  update(state: CarState, brake: number, visible = true): void {
    this.group.visible = visible;
    this.blobShadow.visible = visible;
    if (!visible) return;
    const heave = state.suspension.reduce((sum, value) => sum + value, 0) / 4;
    this.group.position.set(state.x, state.y + 0.02, state.z);
    this.group.rotation.set(0, -state.yaw, 0);
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    this.body.position.y = heave * 0.55;
    this.body.rotation.x = THREE.MathUtils.clamp(state.sideSpeed * 0.016 + state.yawRate * speed * 0.0022, -0.085, 0.085);
    this.body.rotation.z = THREE.MathUtils.clamp(-state.loadTransfer * 0.55 + (state.suspension[0] + state.suspension[1] - state.suspension[2] - state.suspension[3]) * 0.08, -0.055, 0.055);
    this.wheelSteer.forEach((wheel, index) => {
      wheel.rotation.y = wheel.userData.steered ? -state.steerAngle : 0;
      wheel.position.y = 0.34 + state.suspension[index] * 0.72;
    });
    for (const wheel of this.wheelSpin) wheel.rotation.z = -state.wheelSpin;
    if (!this.ghost) {
      this.brakeMaterial.emissiveIntensity = 0.65 + brake * 2.6;
      this.headlightMaterial.emissiveIntensity = 1.35;
    }
    this.blobShadow.position.set(state.x, state.y + 0.035, state.z);
    this.blobShadow.rotation.z = state.yaw;
  }
}

export class Effects {
  readonly group = new THREE.Group();
  private particleCount = 650;
  private positions = new Float32Array(this.particleCount * 3);
  private colors = new Float32Array(this.particleCount * 3);
  private velocities = new Float32Array(this.particleCount * 3);
  private life = new Float32Array(this.particleCount);
  private maxLife = new Float32Array(this.particleCount);
  private cursor = 0;
  private points: THREE.Points;
  private skidMesh: THREE.InstancedMesh;
  private skidCursor = 0;
  private skidAge = new Float32Array(280).fill(99);
  private skidTimer = 0;
  private dummy = new THREE.Object3D();
  private particleScale = 1;

  constructor() {
    for (let i = 0; i < this.particleCount; i++) this.positions[i * 3 + 1] = -100;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(this.positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(this.colors, 3));
    const material = new THREE.PointsMaterial({
      size: 1.05,
      vertexColors: true,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      sizeAttenuation: true
    });
    this.points = new THREE.Points(geometry, material);
    this.points.frustumCulled = false;
    this.group.add(this.points);

    this.skidMesh = new THREE.InstancedMesh(
      new THREE.PlaneGeometry(1.25, 0.30),
      new THREE.MeshBasicMaterial({ color: 0x111315, transparent: true, opacity: 0.42, depthWrite: false }),
      280
    );
    this.skidMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.skidMesh.frustumCulled = false;
    this.skidMesh.renderOrder = 3;
    for (let i = 0; i < 280; i++) {
      this.dummy.position.set(0, -100, 0);
      this.dummy.scale.setScalar(0.001);
      this.dummy.updateMatrix();
      this.skidMesh.setMatrixAt(i, this.dummy.matrix);
    }
    this.group.add(this.skidMesh);
  }

  setParticleScale(scale: number): void {
    this.particleScale = scale;
    (this.points.material as THREE.PointsMaterial).size = 0.8 + scale * 0.35;
  }

  private spawnParticle(x: number, y: number, z: number, vx: number, vy: number, vz: number, color: THREE.Color, life: number): void {
    const i = this.cursor;
    this.cursor = (this.cursor + 1) % this.particleCount;
    this.positions[i * 3] = x;
    this.positions[i * 3 + 1] = y;
    this.positions[i * 3 + 2] = z;
    this.velocities[i * 3] = vx;
    this.velocities[i * 3 + 1] = vy;
    this.velocities[i * 3 + 2] = vz;
    this.colors[i * 3] = color.r;
    this.colors[i * 3 + 1] = color.g;
    this.colors[i * 3 + 2] = color.b;
    this.life[i] = life;
    this.maxLife[i] = life;
  }

  update(dt: number, state: CarState, handbrake: boolean): void {
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    const loose = state.surface === "gravel" || state.surface === "dirt" || state.surface === "grass";
    const smokeRate = (state.skid > 0.22 && speed > 7) || (loose && speed > 9) || (handbrake && speed > 6)
      ? Math.round((loose ? 3 : 2) * this.particleScale)
      : 0;
    const fx = Math.cos(state.yaw);
    const fz = Math.sin(state.yaw);
    const rx = -fz;
    const rz = fx;
    const smokeColor = new THREE.Color(loose ? 0xb99a72 : 0xd8dde0);
    for (let n = 0; n < smokeRate; n++) {
      const side = n % 2 === 0 ? -0.82 : 0.82;
      const jitter = (Math.random() - 0.5) * 0.35;
      this.spawnParticle(
        state.x - fx * 1.38 + rx * side,
        state.y + 0.28,
        state.z - fz * 1.38 + rz * side,
        -state.vx * 0.16 + rx * jitter,
        0.75 + Math.random() * 0.8,
        -state.vz * 0.16 + rz * jitter,
        smokeColor,
        0.65 + Math.random() * 0.75
      );
    }
    if (state.nitroActive) {
      for (let n = 0; n < 2; n++) {
        this.spawnParticle(
          state.x - fx * 2.45 + rx * (n ? 0.48 : -0.48),
          state.y + 0.36,
          state.z - fz * 2.45 + rz * (n ? 0.48 : -0.48),
          -fx * 9,
          0.25,
          -fz * 9,
          new THREE.Color(0x63c7ff),
          0.28
        );
      }
    }

    for (let i = 0; i < this.particleCount; i++) {
      if (this.life[i] <= 0) continue;
      this.life[i] -= dt;
      if (this.life[i] <= 0) {
        this.positions[i * 3 + 1] = -100;
        continue;
      }
      this.velocities[i * 3 + 1] += dt * 0.55;
      this.velocities[i * 3] *= Math.exp(-dt * 1.8);
      this.velocities[i * 3 + 2] *= Math.exp(-dt * 1.8);
      this.positions[i * 3] += this.velocities[i * 3] * dt;
      this.positions[i * 3 + 1] += this.velocities[i * 3 + 1] * dt;
      this.positions[i * 3 + 2] += this.velocities[i * 3 + 2] * dt;
    }
    (this.points.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.points.geometry.attributes.color as THREE.BufferAttribute).needsUpdate = true;

    this.skidTimer -= dt;
    if ((state.skid > 0.30 || handbrake) && speed > 7 && this.skidTimer <= 0) {
      this.skidTimer = 0.045;
      for (const side of [-0.82, 0.82]) {
        const i = this.skidCursor;
        this.skidCursor = (this.skidCursor + 1) % 280;
        this.skidAge[i] = 0;
        this.dummy.position.set(
          state.x - fx * 1.36 + rx * side,
          state.y + 0.045,
          state.z - fz * 1.36 + rz * side
        );
        this.dummy.rotation.set(-Math.PI / 2, 0, state.yaw);
        this.dummy.scale.setScalar(1);
        this.dummy.updateMatrix();
        this.skidMesh.setMatrixAt(i, this.dummy.matrix);
      }
      this.skidMesh.instanceMatrix.needsUpdate = true;
    }
    let skidChanged = false;
    for (let i = 0; i < 280; i++) {
      if (this.skidAge[i] > 14) continue;
      this.skidAge[i] += dt;
      if (this.skidAge[i] > 14) {
        this.dummy.position.set(0, -100, 0);
        this.dummy.scale.setScalar(0.001);
        this.dummy.rotation.set(0, 0, 0);
        this.dummy.updateMatrix();
        this.skidMesh.setMatrixAt(i, this.dummy.matrix);
        skidChanged = true;
      }
    }
    if (skidChanged) this.skidMesh.instanceMatrix.needsUpdate = true;
  }
}
