import { useRef, useEffect } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { STEMS, STEM_COLORS } from '../utils/constants';

export default function Visualization({ vizData, currentTime, stemVisible }) {
  const containerRef = useRef(null);
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const controlsRef = useRef(null);
  const stemMeshesRef = useRef({});
  const stemLinesRef = useRef({});
  const stemFrameDataRef = useRef({});
  const rafRef = useRef(null);

  // Init Three.js once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(60, container.clientWidth / container.clientHeight, 0.1, 500);
    camera.position.set(30, 25, 30);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 0.5;

    sceneRef.current = scene;
    cameraRef.current = camera;
    rendererRef.current = renderer;
    controlsRef.current = controls;

    const handleResize = () => {
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    window.addEventListener('resize', handleResize);

    // Animation loop
    const animate = () => {
      rafRef.current = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      window.removeEventListener('resize', handleResize);
      cancelAnimationFrame(rafRef.current);
      renderer.dispose();
      container.removeChild(renderer.domElement);
    };
  }, []);

  // Build geometry when vizData changes
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !vizData) return;

    // Clear previous
    while (scene.children.length) scene.remove(scene.children[0]);
    stemMeshesRef.current = {};
    stemLinesRef.current = {};
    stemFrameDataRef.current = {};

    const frames = vizData.frames;

    for (const stem of STEMS) {
      const stemFrames = frames.filter(f => f.stem === stem);
      if (stemFrames.length === 0) continue;

      stemFrames.sort((a, b) => a.time - b.time);

      const geo = new THREE.BufferGeometry();
      const positions = new Float32Array(stemFrames.length * 3);
      const colors = new Float32Array(stemFrames.length * 3);
      const col = STEM_COLORS[stem];

      stemFrameDataRef.current[stem] = stemFrames.map((f, i) => ({ time: f.time, index: i }));

      for (let i = 0; i < stemFrames.length; i++) {
        const f = stemFrames[i];
        positions[i * 3] = f.pos[0];
        positions[i * 3 + 1] = f.pos[1];
        positions[i * 3 + 2] = f.pos[2];
        colors[i * 3] = col.r;
        colors[i * 3 + 1] = col.g;
        colors[i * 3 + 2] = col.b;
      }

      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

      const mat = new THREE.PointsMaterial({
        size: 0.5,
        vertexColors: true,
        transparent: true,
        opacity: 0.6,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      const points = new THREE.Points(geo, mat);
      scene.add(points);
      stemMeshesRef.current[stem] = points;

      // Line
      const lineGeo = new THREE.BufferGeometry();
      lineGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
      const lineMat = new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.15 });
      const line = new THREE.Line(lineGeo, lineMat);
      scene.add(line);
      stemLinesRef.current[stem] = line;
    }
  }, [vizData]);

  // Progressive reveal based on currentTime
  useEffect(() => {
    if (!vizData) return;

    for (const stem of STEMS) {
      const mesh = stemMeshesRef.current[stem];
      const line = stemLinesRef.current[stem];
      const frameData = stemFrameDataRef.current[stem];
      if (!mesh || !frameData) continue;

      let visibleCount = 0;
      for (let i = 0; i < frameData.length; i++) {
        if (frameData[i].time <= currentTime) visibleCount = i + 1;
        else break;
      }

      mesh.geometry.setDrawRange(0, visibleCount);
      line.geometry.setDrawRange(0, visibleCount);
    }
  }, [vizData, currentTime]);

  // Toggle stem visibility
  useEffect(() => {
    for (const stem of STEMS) {
      if (stemMeshesRef.current[stem]) stemMeshesRef.current[stem].visible = stemVisible[stem];
      if (stemLinesRef.current[stem]) stemLinesRef.current[stem].visible = stemVisible[stem];
    }
  }, [stemVisible]);

  return <div ref={containerRef} className="canvas-container" />;
}
